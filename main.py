import os
from dotenv import load_dotenv

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore

load_dotenv() # load all the environment variables from the .env file

print("Initializing all components...")

embeddings = OpenAIEmbeddings()
llm = ChatOpenAI(model="gpt-6.2-sol")

vectorstore = PineconeVectorStore(
    index_name=os.environ["INDEX_NAME"],
    embedding=embeddings
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 3}) # only take the top 3 relevant results from the vectorstore

prompt_template = ChatPromptTemplate.from_template(
    "You are a helpful assistant that answers questions based on the context below. If you don't know the answer, just say you don't know. Do not try to make up an answer.\n"
    "Context: {context}\n"
    "Question: {question}\n"
    "Answer: """
)

def format_docs(docs):
    """Format the retrieved documents into a single string for the prompt."""
    return "\n".join([doc.page_content for doc in docs])

def retrieval_chain_without_lcel(query: str):
    """ 
    Simple retrieval chain without LCEL.
    Manually retrives documents, formats them, and generates a response.

    Limitations:
    - Manual step-by-step execution
    - No built-in streaming support
    - No async support without additional code
    - Harder to compose with other chains
    - More verbose and error-prone
    """
    # Step 1: Retrieve relevant documents
    docs = retriever.invoke(query)

    # Step 2: Format the retrieved documents into a single string
    context = format_docs(docs)

    # Step 3: Format the prompt with context and question
    messages = prompt_template.format_messages(context=context, question=query)

    # Step 4: Invoke the LLM with the formatted messages
    response = llm.invoke(messages)

    # Step 5: Return the response
    return response.content

   

if __name__ == '__main__':
    print("Retrieving...")


 # Query
    query = "what is Pinecone in machine learning?"

    # ========================================================================
    # Option 0: Raw invocation without RAG
    # ========================================================================
    print("\n" + "=" * 70)
    print("IMPLEMENTATION 0: Raw LLM Invocation (No RAG)")
    print("=" * 70)
    result_raw = llm.invoke([HumanMessage(content=query)])
    print("\nAnswer:")
    print(result_raw.content)

    # ========================================================================
    # Option 1: Use implementation WITHOUT LCEL
    # ========================================================================
    print("\n" + "=" * 70)
    print("IMPLEMENTATION 1: Without LCEL")
    print("=" * 70)
    result_without_lcel = retrieval_chain_without_lcel(query)
    print("\nAnswer:")
    print(result_without_lcel)
