from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

load_dotenv()

URLS = [
    "https://lilianweng.github.io/posts/2023-06-23-agent/",
    "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
    "https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/",
]

# Shorter chunks are page leftovers such as tags, which pollute search results.
MIN_CHUNK_CHARS = 50

vectorstore = Chroma(
    collection_name="rag-chroma",
    persist_directory="./.chroma",
    embedding_function=OpenAIEmbeddings(),
)

retriever = vectorstore.as_retriever()


def ingest() -> None:
    """Download the posts, split them, and rebuild the vector store."""
    # Imported here because only ingestion needs them, and they are slow to load.
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_unstructured import UnstructuredLoader

    docs = []
    for url in URLS:
        loader = UnstructuredLoader(
            web_url=url, chunking_strategy="basic", max_characters=1000000
        )
        docs.extend(loader.load())

    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=250, chunk_overlap=0
    )
    doc_splits = [
        doc
        for doc in text_splitter.split_documents(docs)
        if len(doc.page_content.strip()) >= MIN_CHUNK_CHARS
    ]

    # Clear old chunks first so that running this again doesn't add duplicates.
    vectorstore.reset_collection()
    vectorstore.add_documents(doc_splits)
    print(f"Stored {len(doc_splits)} chunks")


if __name__ == "__main__":
    ingest()
