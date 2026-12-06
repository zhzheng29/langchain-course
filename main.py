# ============================================================================
# search-agent: a ReAct agent that can search the web
#
# The LLM decides by itself WHEN to call the search tool and with what query,
# reads the results, and then writes an answer. create_agent() runs that loop:
#   question -> LLM -> (tool call -> tool result -> LLM)* -> final answer
# ============================================================================

# ============================================================================
# SETUP
# ============================================================================
from dotenv import load_dotenv  # reads the .env file into environment variables

# Load .env BEFORE the other imports. Some objects below are created at import
# time (TavilySearch() needs TAVILY_API_KEY right away), so the keys must already
# be in the environment. LangSmith tracing turns on here too if set in .env.
load_dotenv()

# create_agent: builds a ready-made agent (an LLM + tools + the ReAct loop)
from langchain.agents import create_agent

# @tool: decorator that turns a plain Python function into a tool the LLM can call.
# It reads the function's name, type hints and docstring to describe the tool to the LLM.
from langchain.tools import tool

# A HumanMessage is one chat message "from the user" (role = user)
from langchain_core.messages import HumanMessage

# ChatOpenAI: OpenAI chat model client (only used by the commented-out llm line)
from langchain_openai import ChatOpenAI

# ChatOllama: a model running locally through Ollama (free, no API key)
from langchain_ollama import ChatOllama

# Option A (commented out): the raw Tavily SDK, wrapped in our own @tool below
#from tavily import TavilyClient

# Option B (used): LangChain's ready-made Tavily search tool. Reads TAVILY_API_KEY.
from langchain_tavily import TavilySearch

# Option A's client. Commented out, so the name `tavily` doesn't exist in this file.
#tavily = TavilyClient()

# ============================================================================
# TOOL (Option A: hand-written)
# Kept for reference: it is NOT passed to the agent below (tools = [TavilySearch()]).
# Calling it as-is would raise NameError, because `tavily = TavilyClient()` above
# is commented out. Uncomment both lines to switch to this version.
# ============================================================================
@tool  # the LLM sees: name "search", arg `query: str`, and the docstring as the description
def search(query: str) -> str:

    """
    Tool that searches over internet
    Args:
        query (str): The search query
    Returns:
        str: The search result
    """
    print(f"Searching for: {query}")  # shows each query the LLM decides to search for
    return tavily.search(query=query)  # Tavily web search; returns the results to the LLM
    # Fake result for testing without an API key: proves the LLM uses the tool's
    # answer (however absurd) instead of its own knowledge.
    #return "Weather in Taiyuan is raining fire and snowing ice, with a temperature of 100 degrees Celsius."

# ============================================================================
# AGENT
# ============================================================================
# The "brain". OpenAI version commented out; a tiny local Qwen model through Ollama
# is used instead (`ollama pull qwen3.5:0.8b` first). Small models may call tools poorly.
#llm = ChatOpenAI(model="gpt-5", temperature=0)
llm = ChatOllama(model="qwen3.5:0.8b", temperature=0)  # temperature=0 -> least random

# The tools the agent may call. Option A would be: tools = [search]
#tools = [search]
tools = [TavilySearch()]  # Option B: LangChain's built-in Tavily tool

# Build the agent: LLM + tools + the loop that keeps calling tools until the
# LLM answers without asking for one. Nothing runs yet.
agent = create_agent(model=llm, tools=tools)


def main():  # runs one question through the agent
    print("Hello from search-agent!")  # sanity check that the script started
    # The agent's input is a dict with a "messages" list (the chat so far).
    # A live-weather question forces a search: the model can't know it from training data.
    result = agent.invoke({"messages": [HumanMessage(content="What is the weather like in Taiyuan now?")]})
    # result is a dict: result["messages"] holds the WHOLE conversation:
    #   HumanMessage -> AIMessage(tool_calls) -> ToolMessage(results) -> ... -> final AIMessage
    # The final answer is result["messages"][-1].content
    print(result)


# ============================================================================
# MAIN: runs only when you execute `python main.py`
# ============================================================================
if __name__ == "__main__":
    main()
