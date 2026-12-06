"""
react.py — creates the TOOLS and the LLM (language model) used by the agent.

BIG PICTURE
-----------
An agent needs two ingredients:
    1. Tools: Python functions/objects the LLM is allowed to ask us to run
       (e.g. "search the web", "triple a number").
    2. An LLM that KNOWS about those tools, so that instead of only replying
       with text, it can reply with a "tool call" request like
       {"name": "triple", "args": {"num": 5}}.

This file builds both and exposes them as two variables:
    - tools -> a list of tool objects
    - llm   -> a chat model with the tools "bound" (attached) to it
Other files (nodes.py) import them with: from react import llm, tools
"""

# load_dotenv: reads the ".env" file and loads its key=value pairs
# (e.g. OPENAI_API_KEY, TAVILY_API_KEY) into environment variables, so
# ChatOpenAI and TavilySearch can find your API keys automatically.
from dotenv import load_dotenv

# tool: a "decorator" from LangChain. Putting @tool above a normal Python
# function turns it into a LangChain Tool object. The Tool keeps:
#   - a name (the function name, e.g. "triple")
#   - a description (taken from the function's docstring)
#   - an argument schema (taken from the type hints, e.g. num: float)
# The LLM reads the name/description/schema to decide when and how to use it.
from langchain_core.tools import tool

# ChatOpenAI: a LangChain class that wraps OpenAI's chat models (like GPT-4o).
# Creating a ChatOpenAI object gives you something you can .invoke() with
# messages, and it returns an AIMessage (the model's reply).
from langchain_openai import ChatOpenAI

# TavilySearch: a ready-made LangChain tool (a class) that searches the web
# using the Tavily search API. When run, it returns search results
# (titles, URLs, text snippets) that the LLM can read.
from langchain_tavily import TavilySearch

# Actually load the variables from the .env file.
load_dotenv()


@tool
def triple(num: float) -> float:
    """
    param num: a number to triple
    returns: the triple of the input number
    """
    # NOTE FOR BEGINNERS: the docstring above is NOT just a comment here —
    # @tool sends it to the LLM as the tool's description, so keep it clear.
    #
    # What it is:   a Tool object (because of @tool), built from this function.
    # What it does: multiplies the input number by 3.
    # Returns:      a float, e.g. triple(5) -> 15.0
    # float(num) makes sure the input is a number with decimals, even if the
    # LLM passes something like the string "5".
    return float(num) * 3


# tools: a Python list holding every tool the agent may use.
#   - TavilySearch(max_results=1): a web-search tool object that returns only
#     the single best search result (keeps the answer short and cheap).
#   - triple: the Tool object created above with @tool.
# This same list is used twice: to tell the LLM which tools exist (below),
# and to build the ToolNode that actually runs them (in nodes.py).
tools = [TavilySearch(max_results=1), triple]

# llm: the chat model the agent "thinks" with.
#   - ChatOpenAI(model="gpt-4o-mini", temperature=0)
#       model="gpt-4o-mini": which OpenAI model to use (small, fast, cheap).
#       temperature=0: makes answers as consistent/predictable as possible
#                      (higher values = more random/creative).
#   - .bind_tools(tools): returns a NEW model object that sends the tools'
#       names, descriptions and argument schemas to OpenAI with every request.
#       This lets the model reply with tool calls (stored in
#       response.tool_calls) instead of — or in addition to — plain text.
# Note: the LLM never runs the tools itself; it only ASKS for them.
# Running them is the job of tool_node in nodes.py.
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0).bind_tools(tools)
