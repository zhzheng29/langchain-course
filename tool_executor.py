"""
tool_executor.py — runs the web searches the LLM asks for.

BIG PICTURE
-----------
The draft and revise steps never search the web themselves. They reply
with a tool call such as:

    AnswerQuestion(answer="...", reflection=..., search_queries=["q1", "q2"])

This file builds execute_tools, the graph node that:
    1. reads that tool call from the last AIMessage,
    2. runs every query in search_queries on Tavily (a web search API),
    3. returns the results as a ToolMessage, added to the conversation.

The revise step then reads those results to improve the answer.
main.py imports execute_tools and adds it to the graph as "execute_tools".
"""

# load_dotenv: reads the ".env" file and loads API keys (e.g. TAVILY_API_KEY)
# into environment variables, so TavilySearch can authenticate.
from dotenv import load_dotenv

# Load the .env file NOW, before the imports below need the keys.
load_dotenv()

# TavilySearch: a ready-made LangChain tool (a class) that searches the web
# with the Tavily API and returns results (titles, URLs, text snippets).
from langchain_tavily import TavilySearch

# StructuredTool: a LangChain class that turns a normal Python function into
# a Tool object, with a name and argument schema.
from langchain_core.tools import StructuredTool

# ToolNode: a ready-made LangGraph node. When it runs, it looks at the tool
# calls in the LAST message, runs the tool with the MATCHING NAME for each
# call, and returns the results as ToolMessages.
from langgraph.prebuilt import ToolNode

# Our Pydantic classes from schemas.py. Only their names are used here,
# to name the tools (see execute_tools below).
from schemas import AnswerQuestion, ReviseAnswer

# tavily_tool: a TavilySearch object that returns up to 5 results per query.
tavily_tool = TavilySearch(max_results=5)


# run_queries: the function that actually does the searching.
#   Parameters:
#     search_queries (list[str]): the queries from the LLM's tool call,
#       e.g. ["AI consultant salaries US", "top AI consulting firms"].
#     **kwargs: collects every OTHER field of the tool call (answer,
#       reflection, references) into a dict and ignores it. Needed because
#       the LLM's tool call contains all those fields, not just the queries.
#   What it does: .batch(...) runs all the searches in parallel.
#   Returns: a list with one search result per query.
def run_queries(search_queries: list[str], **kwargs):
    """Run the genrated queries."""
    return tavily_tool.batch([{"query": query} for query in search_queries])


# execute_tools: a ToolNode holding TWO tools that both run run_queries.
#
# The trick: ToolNode picks the tool by NAME. The LLM's tool calls are named
# after the schema it was forced to use ("AnswerQuestion" from the draft,
# "ReviseAnswer" from the revision). So we register run_queries under both
# names — AnswerQuestion.__name__ is just the string "AnswerQuestion" — and
# whichever step produced the call, its search_queries get searched.
#
# StructuredTool.from_function(func, name=...): wraps run_queries as a Tool
# with that name.
#
# Returns (when the node runs): {"messages": [ToolMessage(...)]}, one
# ToolMessage per tool call, holding the search results. Each ToolMessage
# carries the tool call's id, so the LLM can tell which call it answers.
execute_tools = ToolNode(
    [
        StructuredTool.from_function(run_queries, name=AnswerQuestion.__name__),
        StructuredTool.from_function(run_queries, name=ReviseAnswer.__name__),
    ]
)
