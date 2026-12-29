import asyncio
import hashlib # to build stable chunk ids
import os # import and reference env variables
import re # regex
import ssl # to create ssl context
import sys
from collections import defaultdict
from typing import Any, Awaitable, Callable, Dict, List, Tuple, TypeVar

import certifi # get a valid certificates to attach to http requests
import requests # to download the llm.txt file from langchain website
from dotenv import load_dotenv

from langchain_text_splitters import RecursiveCharacterTextSplitter # split the document
from langchain_chroma import Chroma # Chroma vector store if index everything locally
from langchain_pinecone import PineconeVectorStore # cloud-based vector store
from langchain_core.documents import Document # the abstract in langchain that represent documents that can be processed, splitted and indexed with content and metadata 
from langchain_openai import OpenAIEmbeddings
from langchain_tavily import TavilyCrawl, TavilyExtract, TavilyMap # main driver to get the documents online

from logger import (Colors, log_error, log_header, log_info, log_success,
                    log_warning)

load_dotenv()

# Configure SSL context to use certifi certificates
ssl_context = ssl.create_default_context(cafile=certifi.where())
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()


embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    show_progress_bar=False,
    chunk_size=50,
    retry_min_seconds=10,
)
# vectorstore = Chroma(persist_directory="chroma_db", embedding_function=embeddings)
vectorstore = PineconeVectorStore(
    index_name="langchain-docs", embedding=embeddings
)
tavily_extract = TavilyExtract()
tavily_map = TavilyMap(max_depth=5, max_breadth=20, max_pages=1000)
tavily_crawl = TavilyCrawl()

LLMS_TXT = "https://docs.langchain.com/llms.txt"

MAX_ATTEMPTS = 3  # tries per batch before giving up on it
RETRY_BASE_DELAY = 5  # seconds; doubles after each failed try

T = TypeVar("T")


async def with_retries(label: str, func: Callable[[], Awaitable[T]]) -> T:
    """Run func, retrying with exponential backoff. Raises the last error if every try fails."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return await func()
        except Exception as e:
            if attempt == MAX_ATTEMPTS:
                raise
            delay = RETRY_BASE_DELAY * 2 ** (attempt - 1)
            log_warning(f"{label}: attempt {attempt}/{MAX_ATTEMPTS} failed ({e}); retrying in {delay}s")
            await asyncio.sleep(delay)


def get_documentation_urls() -> List[str]:
    """Find every LangChain Python docs page through the site's llms.txt."""
    llms_txt = requests.get(LLMS_TXT, timeout=30).text
    python_line = next(line for line in llms_txt.splitlines() if "Build / Python" in line)
    python_index = re.search(r"\((https://\S+?\.txt)\)", python_line).group(1)
    index = requests.get(python_index, timeout=30).text
    urls = re.findall(r"\((https://docs\.langchain\.com/\S+?\.md)\)", index)
    return [url for url in urls if "/oss/python/" in url]


def chunk_urls(urls: List[str], chunk_size: int = 20) -> List[List[str]]:
    """Split the URLs into batches for TavilyExtract."""
    return [urls[i : i + chunk_size] for i in range(0, len(urls), chunk_size)]


async def extract_batch(urls: List[str], batch_num: int) -> Dict[str, Any]:
    """Extract one batch of URLs with TavilyExtract, retrying if the request fails."""
    log_info(f"🔄 TavilyExtract: Processing batch {batch_num} with {len(urls)} URLs")
    response = await with_retries(
        f"TavilyExtract batch {batch_num}",
        lambda: tavily_extract.ainvoke(input={"urls": urls}),
    )
    log_success(
        f"TavilyExtract: Completed batch {batch_num} - {len(response.get('results', []))} pages"
    )
    return response


async def async_extract(url_batches: List[List[str]]) -> Tuple[List[Document], List[str]]:
    """Extract all batches concurrently and turn each page into a LangChain Document.

    Returns the documents and the URLs that could not be extracted.
    """
    log_header("DOCUMENT EXTRACTION PHASE")
    tasks = [extract_batch(batch, i + 1) for i, batch in enumerate(url_batches)]
    responses = await asyncio.gather(*tasks, return_exceptions=True)

    all_docs = []
    failed_urls = []
    for batch_num, (batch, response) in enumerate(zip(url_batches, responses), start=1):
        if isinstance(response, BaseException):
            log_error(f"TavilyExtract: Batch {batch_num} failed after {MAX_ATTEMPTS} tries - {response}")
            failed_urls.extend(batch)
            continue
        # Tavily reports pages it could not fetch separately, as {"url": ..., "error": ...}
        for failed in response.get("failed_results", []):
            log_error(f"TavilyExtract: Could not extract {failed.get('url')} - {failed.get('error')}")
            failed_urls.append(failed.get("url"))
        for result in response.get("results", []):
            if not result.get("raw_content"):
                log_error(f"TavilyExtract: No content for {result.get('url')}")
                failed_urls.append(result.get("url"))
                continue
            all_docs.append(
                Document(
                    page_content=result["raw_content"],
                    metadata={"source": result["url"]},
                )
            )
    log_success(f"TavilyExtract: Extracted {len(all_docs)} documents")
    return all_docs, failed_urls


def assign_chunk_ids(chunks: List[Document]) -> List[str]:
    """Give every chunk a stable id: a hash of its source URL and its position in that page.

    Rerunning the pipeline produces the same ids, so Pinecone overwrites the existing
    vectors instead of adding duplicates.
    """
    position_in_page: Dict[str, int] = defaultdict(int)
    ids = []
    for chunk in chunks:
        source = chunk.metadata["source"]
        position = position_in_page[source]
        position_in_page[source] += 1
        chunk.metadata["chunk_index"] = position
        ids.append(hashlib.sha256(f"{source}#{position}".encode()).hexdigest()[:32])
    return ids


async def index_documents_async(documents: List[Document], batch_size: int = 50) -> int:
    """Upsert documents in batches asynchronously. Returns the number of failed batches."""
    log_header("VECTOR STORAGE PHASE")
    log_info(
        f"📚 VectorStore Indexing: Preparing to add {len(documents)} documents to vector store",
        Colors.DARKCYAN,
    )

    ids = assign_chunk_ids(documents)

    # Create batches
    batches = [
        (documents[i : i + batch_size], ids[i : i + batch_size])
        for i in range(0, len(documents), batch_size)
    ]

    log_info(
        f"📦 VectorStore Indexing: Split into {len(batches)} batches of {batch_size} documents each"
    )

    # Process all batches concurrently
    async def add_batch(batch: List[Document], batch_ids: List[str], batch_num: int):
        try:
            await with_retries(
                f"VectorStore batch {batch_num}",
                lambda: asyncio.to_thread(vectorstore.add_documents, batch, ids=batch_ids),
            )
            log_success(
                f"VectorStore Indexing: Successfully added batch {batch_num}/{len(batches)} ({len(batch)} documents)"
            )
        except Exception as e:
            log_error(f"VectorStore Indexing: Failed to add batch {batch_num} after {MAX_ATTEMPTS} tries - {e}")
            return False
        return True

    # Process batches concurrently
    tasks = [add_batch(batch, batch_ids, i + 1) for i, (batch, batch_ids) in enumerate(batches)]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    # Count successful batches
    successful = sum(1 for result in results if result is True)

    if successful == len(batches):
        log_success(
            f"VectorStore Indexing: All batches processed successfully! ({successful}/{len(batches)})"
        )
    else:
        log_error(
            f"VectorStore Indexing: Processed {successful}/{len(batches)} batches successfully"
        )
    return len(batches) - successful


async def main():
    """Main async function to orchestrate the entire process."""
    log_header("DOCUMENTATION INGESTION PIPELINE")

    log_info(f"📄 llms.txt: Reading the documentation index from {LLMS_TXT}", Colors.PURPLE)
    urls = get_documentation_urls()
    log_success(f"llms.txt: Found {len(urls)} documentation pages")

    url_batches = chunk_urls(urls, chunk_size=20)
    all_docs, failed_urls = await async_extract(url_batches)

    # Split documents into chunks
    log_header("DOCUMENT CHUNKING PHASE")
    log_info(
        f"✂️  Text Splitter: Processing {len(all_docs)} documents with 4000 chunk size and 200 overlap",
        Colors.YELLOW,
    )
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=4000, chunk_overlap=200)
    splitted_docs = text_splitter.split_documents(all_docs)
    log_success(
        f"Text Splitter: Created {len(splitted_docs)} chunks from {len(all_docs)} documents"
    )

    # Process documents asynchronously
    failed_batches = await index_documents_async(splitted_docs, batch_size=500)

    log_header("PIPELINE COMPLETE")
    log_info("📊 Summary:", Colors.BOLD)
    log_info(f"   • URLs found: {len(urls)}")
    log_info(f"   • Documents extracted: {len(all_docs)}")
    log_info(f"   • Pages that failed to extract: {len(failed_urls)}")
    log_info(f"   • Chunks created: {len(splitted_docs)}")
    log_info(f"   • Indexing batches that failed: {failed_batches}")

    if failed_urls or failed_batches:
        for url in failed_urls:
            log_error(f"   Failed page: {url}")
        log_error("Pipeline finished with failures. Rerun it: chunk ids are stable, so nothing is duplicated.")
        return 1
    log_success("🎉 Documentation ingestion pipeline finished successfully!")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))