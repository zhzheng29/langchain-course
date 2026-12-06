# ============================================================================
# ingestion.py: STEP 1 of the RAG pipeline (run after create_index.py)
#
# Load -> Split -> Embed -> Store
#   mediumblog1.txt -> Documents -> ~1000-char chunks -> vectors -> Pinecone index
# After this runs once, main.py can search those chunks to answer questions.
# ============================================================================

# ============================================================================
# IMPORTS
# ============================================================================
import os  # standard library: read environment variables via os.environ

from dotenv import load_dotenv  # reads the .env file into environment variables

# UnstructuredLoader: reads a file (txt, pdf, html, ...) into LangChain Document objects
from langchain_unstructured import UnstructuredLoader

# CharacterTextSplitter: cuts long Documents into smaller chunks of about N characters
from langchain_text_splitters import CharacterTextSplitter

# OpenAIEmbeddings: turns text into vectors (lists of numbers) for similarity search
from langchain_openai import OpenAIEmbeddings

# PineconeVectorStore: LangChain wrapper around a Pinecone index
from langchain_pinecone import PineconeVectorStore

# Copy every KEY=value line in .env into os.environ.
# Needed for OPENAI_API_KEY, PINECONE_API_KEY and INDEX_NAME (and LangSmith tracing).
load_dotenv()

# ============================================================================
# MAIN: runs only when you execute `python ingestion.py`
# ============================================================================
if __name__ == '__main__':
    print("Ingesting...")  # progress message: starting

    # ---- Step 1: LOAD ------------------------------------------------------
    # Set up a loader for the blog post. Creating it reads nothing yet.
    loader = UnstructuredLoader(
        file_path="mediumblog1.txt",  # relative path: run the script from this folder
        # Unstructured splits the file into "elements" (paragraphs, titles, ...);
        # "basic" chunking then merges consecutive elements together...
        chunking_strategy="basic",
        # ...up to this many characters. 1,000,000 is huge on purpose, so the whole
        # blog post stays together and the real splitting happens in Step 2.
        max_characters=1000000,
    )
    # Actually read the file. Returns list[Document]; each Document has
    #   .page_content -> the text
    #   .metadata     -> dict such as {"source": "mediumblog1.txt", ...}
    document = loader.load()

    # ---- Step 2: SPLIT -----------------------------------------------------
    print("Splitting...")  # progress message
    # Why split? An embedding of a whole article is too vague to search well, and the
    # LLM prompt in main.py only has room for a few chunks. Small chunks = precise hits.
    text_splitter = CharacterTextSplitter(
        chunk_size=1000,  # target max chunk length in CHARACTERS (not tokens)
        chunk_overlap=0,  # characters shared between neighbouring chunks (0 = none)
    )
    # Note: CharacterTextSplitter cuts on "\n\n" (blank lines) by default, so a single
    # paragraph longer than 1000 chars stays whole (it just prints a warning).

    # list[Document] in -> list[Document] out (more, smaller ones).
    # Each chunk keeps the metadata of the Document it came from.
    texts = text_splitter.split_documents(document)
    print(f"created {len(texts)} chunks")  # how many pieces will be stored

    # ---- Step 3: EMBED (set up) --------------------------------------------
    # Embedding model: text -> vector of 1536 numbers (text-embedding-3-small by default).
    # Must match the index dimension in create_index.py AND the model used in main.py.
    # Passing the key explicitly is optional: OpenAIEmbeddings reads OPENAI_API_KEY
    # from the environment on its own anyway.
    embeddings = OpenAIEmbeddings(openai_api_key=os.environ.get("OPENAI_API_KEY"))

    # ---- Step 4: STORE -----------------------------------------------------
    print("ingesting...")  # progress message
    # One call does Steps 3 + 4 for real:
    #   - sends every chunk's text to OpenAI to get its vector (costs a few tokens)
    #   - uploads (vector + text + metadata) for each chunk into the Pinecone index
    # The Pinecone client inside reads PINECONE_API_KEY from the environment.
    # The returned vector store object isn't needed here, so it isn't saved.
    PineconeVectorStore.from_documents(
        texts, embeddings, index_name=os.environ["INDEX_NAME"])

    print("ingestion complete")  # the chunks are now searchable from main.py
