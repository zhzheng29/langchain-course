# ============================================================================
# IMPORTS
# ============================================================================
import os  # standard library: read environment variables via os.environ
from operator import itemgetter  # itemgetter("k") builds a function: d -> d["k"]

from dotenv import load_dotenv  # reads the .env file into environment variables

# A HumanMessage is one chat message "from the user" (role = user)
from langchain_core.messages import HumanMessage

# StrOutputParser turns the model's AIMessage into a plain string (its .content)
from langchain_core.output_parsers import StrOutputParser

# ChatPromptTemplate: a prompt with {placeholders} that become chat messages
from langchain_core.prompts import ChatPromptTemplate

# RunnablePassthrough: passes its input through unchanged (.assign adds keys)
from langchain_core.runnables import RunnablePassthrough

# ChatOpenAI: OpenAI chat model client
# OpenAIEmbeddings: turns text into vectors (lists of numbers) for similarity search
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# PineconeVectorStore: LangChain wrapper around a Pinecone index
from langchain_pinecone import PineconeVectorStore

# ============================================================================
# SETUP: runs once when the file is loaded (or imported)
# ============================================================================

# Copy every KEY=value line in .env into os.environ.
# This must run before anything that reads keys (OPENAI_API_KEY, PINECONE_API_KEY,
# INDEX_NAME, LANGSMITH_*). LangSmith tracing turns on here too, because
# LANGSMITH_TRACING=true is now in the environment.
load_dotenv()

print("Initializing all components...")  # progress message: setup is starting

# Embedding model: converts text -> vector. It reads OPENAI_API_KEY from the
# environment. With no model given, it uses text-embedding-3-small (1536 dims),
# which matches the dimension the Pinecone index was created with
# in create_index.py. Query and documents MUST use the same embedding model.
embeddings = OpenAIEmbeddings()

# Chat model that writes the answers. It also reads OPENAI_API_KEY.
# Creating it makes no API call; calls happen on .invoke().
llm = ChatOpenAI(model="gpt-6.2-sol")

# Connect to the existing Pinecone index that ingestion.py filled with chunks.
vectorstore = PineconeVectorStore(
    index_name=os.environ["INDEX_NAME"],  # which index (KeyError if missing in .env)
    embedding=embeddings,  # used to embed each incoming question
)

# Wrap the vector store as a "retriever": a Runnable with
# .invoke(question: str) -> list[Document]
# search_kwargs={"k": 3} -> return only the 3 most similar chunks.
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# The prompt sent to the LLM. {context} and {question} are placeholders filled at
# run time. from_template() makes a template with one user message.
# The adjacent string literals below are joined by Python into ONE string.
prompt_template = ChatPromptTemplate.from_template(
    # Instructions: answer only from the context, to reduce made-up answers
    "You are a helpful assistant that answers questions based on the context below. If you don't know the answer, just say you don't know. Do not try to make up an answer.\n"
    "Context: {context}\n"  # <- retrieved chunks go here
    "Question: {question}\n"  # <- the user's question goes here
    "Answer: "  # the model continues from here
)


def format_docs(docs):  # helper: list[Document] -> one str
    """Format the retrieved documents into a single string for the prompt."""
    # docs is a list of Document objects. Each has:
    #   .page_content -> the chunk's text
    #   .metadata     -> dict such as {"source": "mediumblog1.txt"}
    # Keep only the text and join the chunks with newlines:
    #   [Doc("A"), Doc("B"), Doc("C")] -> "A\nB\nC"
    return "\n".join([doc.page_content for doc in docs])


# ============================================================================
# IMPLEMENTATION 1: Without LCEL (Simple Function-Based Approach)
# ============================================================================


def retrieval_chain_without_lcel(query: str):  # question str in -> answer str out
    """
    Simple retrieval chain without LCEL.
    Manually retrieves documents, formats them, and generates a response.

    Limitations:
    - Manual step-by-step execution
    - No built-in streaming support
    - No async support without additional code
    - Harder to compose with other chains
    - More verbose and error-prone
    """
    # Step 1: Retrieve relevant documents
    #   embeds `query` with OpenAIEmbeddings -> searches Pinecone -> top 3 Documents
    docs = retriever.invoke(query)

    # Step 2: Format the retrieved documents into a single string
    #   list[Document] -> str
    context = format_docs(docs)

    # Step 3: Format the prompt with context and question
    #   fills {context} and {question} -> list of chat messages, e.g. [HumanMessage(...)]
    messages = prompt_template.format_messages(context=context, question=query)

    # Step 4: Invoke the LLM with the formatted messages
    #   API call to OpenAI -> AIMessage (answer text + metadata like token usage)
    response = llm.invoke(messages)

    # Step 5: Return the response
    #   .content is just the answer text (what StrOutputParser does in the LCEL version)
    return response.content


# ============================================================================
# IMPLEMENTATION 2: With LCEL (LangChain Expression Language) - BETTER APPROACH
# ============================================================================
def create_retrieval_chain_with_lcel():  # no input; returns a chain (a Runnable)
    """
    Create a retrieval chain using LCEL (LangChain Expression Language).
    Returns a chain that can be invoked with {"question": "..."}

    Advantages over non-LCEL approach:
    - Declarative and composable: Easy to chain operations with pipe operator (|)
    - Built-in streaming: chain.stream() works out of the box
    - Built-in async: chain.ainvoke() and chain.astream() available
    - Batch processing: chain.batch() for multiple inputs
    - Type safety: Better integration with LangChain's type system
    - Less code: More concise and readable
    - Reusable: Chain can be saved, shared, and composed with other chains
    - Better debugging: LangChain provides better observability tools
    """
    # Each `|` sends the output of the step on its left into the step on its right.
    # Data flow when invoked with {"question": "what is Pinecone?"}:
    retrieval_chain = (  # parentheses let one expression span many lines
        # Step 1: keep the input dict AND add a new "context" key.
        #   in:  {"question": "..."}
        #   out: {"question": "...", "context": "<top-3 docs as one string>"}
        RunnablePassthrough.assign(
            # This mini-chain computes the value of "context":
            #   itemgetter("question") -> pulls the question string out of the dict
            #   retriever              -> embeds it, searches Pinecone, returns 3 Documents
            #   format_docs            -> joins the Documents' text into one string
            context=itemgetter("question") | retriever | format_docs
        )  # end of Step 1
        # Step 2: fill {context} and {question} in the template
        #   out: a prompt value (list of chat messages)
        | prompt_template
        # Step 3: send the messages to the chat model
        #   out: AIMessage (text plus metadata such as token usage)
        | llm
        # Step 4: extract just the text from the AIMessage
        #   out: str (the final answer)
        | StrOutputParser()
    )  # end of the chain expression
    # Nothing has run yet: this only builds the pipeline.
    # It runs when you call retrieval_chain.invoke({"question": ...})
    return retrieval_chain  # hand the built (not yet run) chain to the caller


# ============================================================================
# MAIN: runs only when you execute `python main.py`,
# not when another file does `import main`
# ============================================================================
if __name__ == "__main__":
    print("Retrieving...")  # progress message: setup is done, queries are starting

    # The question used for every implementation below, so you can compare answers
    query = "what is Pinecone in machine learning?"

    # ========================================================================
    # Option 0: Raw invocation without RAG
    # The LLM answers from its training data only: no Pinecone, no context.
    # This is the baseline to compare the RAG answers against.
    # ========================================================================
    print("\n" + "=" * 70)  # "\n" = blank line; "=" * 70 = a line of 70 "=" characters
    print("IMPLEMENTATION 0: Raw LLM Invocation (No RAG)")  # section title
    print("=" * 70)  # closing divider line

    # Wrap the bare question in a HumanMessage (role = user) and send it.
    # llm.invoke() expects a list of messages and returns an AIMessage.
    # This is a real OpenAI API call, so it costs tokens and appears in LangSmith
    # as a single "ChatOpenAI" trace (there's no retriever in this option).
    result_raw = llm.invoke([HumanMessage(content=query)])
    print("\nAnswer:")  # blank line, then the label
    print(result_raw.content)  # AIMessage -> .content is just the answer text

    # ========================================================================
    # Option 1: Use implementation WITHOUT LCEL
    # Retrieve -> format -> prompt -> LLM, done by hand step by step.
    # ========================================================================
    print("\n" + "=" * 70)  # blank line + divider line
    print("IMPLEMENTATION 1: Without LCEL")  # section title
    print("=" * 70)  # closing divider line

    # One call that BUILDS and RUNS everything at once:
    #   retriever.invoke -> format_docs -> prompt_template -> llm.invoke -> .content
    # It returns a plain str. It can only do this one thing: no .stream(),
    # .batch() or .ainvoke(). In LangSmith, the retriever and the LLM call show up
    # as two SEPARATE traces, because this function is plain Python and isn't traced.
    result_without_lcel = retrieval_chain_without_lcel(query)
    print("\nAnswer:")  # blank line, then the label
    print(result_without_lcel)  # already a plain string, so no .content needed

    # ========================================================================
    # Option 2: Use implementation WITH LCEL (Better Approach)
    # Same RAG steps as Option 1, but expressed as one chain object.
    # ========================================================================
    print("\n" + "=" * 70)  # blank line + divider line
    print("IMPLEMENTATION 2: With LCEL - Better Approach")  # section title
    print("=" * 70)  # divider under the title
    # The prints below only display text; they don't run anything
    print("Why LCEL is better:")
    print("- More concise and declarative")  # describe WHAT connects to what, not each step by hand
    print("- Built-in streaming: chain.stream()")  # get the answer piece by piece as it's generated
    print("- Built-in async: chain.ainvoke()")  # run without blocking other work
    print("- Easy to compose with other chains")  # a chain can be one step in a bigger chain
    print("- Better for production use")
    print("=" * 70)  # closing divider line

    # BUILD the pipeline: does NOT run it.
    #   - Calls create_retrieval_chain_with_lcel(), which joins the 4 steps with `|`:
    #       RunnablePassthrough.assign(context=...) | prompt_template | llm | StrOutputParser()
    #   - Returns one RunnableSequence object, stored in chain_with_lcel.
    #   - Nothing is retrieved, no LLM is called, nothing is sent to LangSmith yet.
    #     It's like a recipe that's written down but not cooked yet.
    chain_with_lcel = create_retrieval_chain_with_lcel()

    # RUN the pipeline: .invoke() sends the input in at the top of the chain.
    #   input:  {"question": query}   <- a dict, because the chain starts with
    #                                    itemgetter("question") and the template's
    #                                    {question} placeholder needs that key
    #   Step 1: add "context" -> {"question": ..., "context": "<top-3 chunks>"}
    #   Step 2: fill the prompt template -> chat messages
    #   Step 3: call the LLM -> AIMessage
    #   Step 4: StrOutputParser -> str
    #   output: the final answer as a plain str
    # In LangSmith this is ONE nested trace (RunnableSequence) with the retriever,
    # prompt, LLM and parser grouped inside it.
    # The same chain object could also be used in other ways without rebuilding it:
    #   chain_with_lcel.batch([{"question": q1}, {"question": q2}])  # several at once
    #   for piece in chain_with_lcel.stream({"question": query}):     # piece by piece
    #       print(piece, end="")
    result_with_lcel = chain_with_lcel.invoke({"question": query})
    print("\nAnswer:")  # blank line, then the label
    print(result_with_lcel)  # already a str (StrOutputParser did the .content step)
