# ============================================================================
# create_index.py: STEP 0 of the RAG pipeline (run once, before ingestion.py)
#
# Creates an empty Pinecone index: the "database" that will hold the vectors.
# Order of the three scripts on this branch:
#   1. create_index.py  -> make an empty index with the right shape
#   2. ingestion.py     -> split mediumblog1.txt into chunks, embed, upload
#   3. main.py          -> ask questions answered from those chunks (RAG)
# ============================================================================

# ============================================================================
# IMPORTS
# ============================================================================
import os  # standard library: read environment variables via os.environ

from dotenv import load_dotenv  # reads the .env file into environment variables

# Pinecone: the client object that talks to your Pinecone account (create/delete/list indexes)
# ServerlessSpec: says WHERE the index lives (cloud + region) on Pinecone's serverless tier
from pinecone import Pinecone, ServerlessSpec

# Copy every KEY=value line in .env into os.environ.
# Needed here for PINECONE_API_KEY and INDEX_NAME.
load_dotenv()

# ============================================================================
# MAIN: runs only when you execute `python create_index.py`
# ============================================================================
if __name__ == "__main__":
    # Log in to Pinecone. os.environ["..."] raises KeyError if the key is missing,
    # so a typo in .env fails loudly here instead of later.
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

    # The index name is shared by all three scripts through .env,
    # so ingestion.py and main.py talk to the same index this script creates.
    index_name = os.environ["INDEX_NAME"]

    # WARNING: this makes the script DESTRUCTIVE. If the index already exists, it is
    # deleted along with every vector in it, so you start from a clean slate.
    # After running this you must run ingestion.py again before main.py works.
    if pc.has_index(index_name):  # True if an index with this name is in your account
        print(f"Index '{index_name}' found, deleting...")
        pc.delete_index(index_name)  # remove the index and all its data

    # Create a new, empty index. Its settings can't be changed later.
    pc.create_index(
        name=index_name,
        vector_type="dense",  # ordinary embeddings: every one of the numbers is filled in
        # Every vector stored here must be exactly this long. 1536 is the output size of
        # OpenAI's text-embedding-3-small, which OpenAIEmbeddings() uses by default in
        # ingestion.py and main.py. A different embedding model -> a different number.
        dimension=1536,  # OpenAIEmbeddings default (text-embedding-3-small)
        # How "similar" is measured when searching: cosine compares the angle between
        # two vectors (1 = same direction/meaning, 0 = unrelated). Good for text embeddings.
        metric="cosine",
        # Serverless: Pinecone manages the servers; you just pick the cloud and region.
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
    print(f"Index '{index_name}' created")  # done: the index exists but holds 0 vectors
