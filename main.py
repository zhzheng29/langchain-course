from dotenv import load_dotenv

load_dotenv()

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
#from tavily import TavilyClient
from langchain_tavily import TavilySearch

#tavily = TavilyClient()

@tool
def search(query: str) -> str:

    """
    Tool that searches over internet
    Args:
        query (str): The search query
    Returns:
        str: The search result
    """
    print(f"Searching for: {query}")
    return tavily.search(query=query)
    #return "Weather in Taiyuan is raining fire and snowing ice, with a temperature of 100 degrees Celsius."

#llm = ChatOpenAI(model="gpt-5", temperature=0)
llm = ChatOllama(model="qwen3.5:0.8b", temperature=0)
#tools = [search]
tools = [TavilySearch()]
agent = create_agent(model=llm, tools=tools)


def main():
    print("Hello from search-agent!")
    result = agent.invoke({"messages": [HumanMessage(content="What is the weather like in Taiyuan now?")]})
    print(result)
if __name__ == "__main__":
    main()
