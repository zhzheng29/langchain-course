"""
nodes.py — the "nodes" (steps) of a ReAct agent graph built with LangGraph.

BIG PICTURE
-----------
A ReAct agent loops between two steps:
    1. REASON: the LLM reads the conversation and decides what to do next.
       Either it answers the user directly, or it asks to call a tool
       (e.g. "search the web for X" or "triple the number 5").
    2. ACT:    if the LLM asked for a tool, we actually run that tool and
       add its result to the conversation. Then we go back to step 1.

In LangGraph, each step is called a "node". This file defines the two nodes:
    - run_agent_reasoning  -> the REASON step (a plain Python function)
    - tool_node            -> the ACT step (a ready-made ToolNode object)

Another file (the graph/main file) wires these nodes together with edges
to form the loop. This file only defines the pieces.
"""

# load_dotenv: a function that reads a ".env" file in the project folder and
# loads the key=value pairs in it (e.g. OPENAI_API_KEY, TAVILY_API_KEY) into
# environment variables, so libraries can find your API keys automatically.
from dotenv import load_dotenv

# MessagesState: a ready-made "state" type from LangGraph.
#   - What it is: a TypedDict (basically a dictionary with a known shape) that
#     looks like {"messages": [message1, message2, ...]}.
#   - What it's for: it is the shared "memory" that is passed from node to node
#     in the graph. Every node receives the current state and returns updates.
#   - Special behavior: when a node returns {"messages": ...}, LangGraph does
#     NOT replace the list — it APPENDS the new message(s) to the existing list.
#     So the conversation history keeps growing.
from langgraph.graph import MessagesState

# ToolNode: a prebuilt LangGraph node (a class) that knows how to run tools.
#   - When given the state, it looks at the LAST message (which should be the
#     LLM's reply). If that reply contains "tool calls" (requests like
#     "call triple with num=5"), ToolNode runs the matching tool(s).
#   - It returns the results as ToolMessage objects, which get appended to
#     state["messages"] so the LLM can see them on the next reasoning step.
from langgraph.prebuilt import ToolNode

# Import objects created in react.py:
#   - llm:   a ChatOpenAI model (gpt-4o-mini) that has been "bound" to our tools
#            via .bind_tools(tools). Binding tells the model which tools exist,
#            what they are called, and what arguments they take, so the model
#            can choose to request them in its reply.
#   - tools: a Python list of tool objects: [TavilySearch(...), triple].
#            TavilySearch = a web search tool; triple = multiplies a number by 3.
from react import llm, tools

# Actually load the variables from the .env file (API keys, etc.).
# Returns True if a .env file was found and loaded, otherwise False
# (we don't use the return value here).
load_dotenv()

# SYSTEM_MESSAGE: a plain Python string (str).
# A "system message" is a special instruction sent to the LLM before the
# conversation. It sets the model's role/behavior. The user never sees it.
# The triple quotes """ ... """ let a string span multiple lines.
SYSTEM_MESSAGE = """
You are a helpful assistant that ca use tools to answer questions.
"""


def run_agent_reasoning(state: MessagesState) -> MessagesState:
    """
    The REASON node of the ReAct agent.

    What it is:
        A regular Python function. LangGraph will call it automatically
        whenever the graph reaches this node.

    Parameter:
        state (MessagesState): a dict like {"messages": [...]} holding the
            whole conversation so far — the user's question, earlier LLM
            replies, and any tool results.

    What it does:
        1. Builds a list of messages to send to the LLM:
             [system message, ...all messages in the conversation...]
        2. Calls the LLM with that list (llm.invoke).
        3. Wraps the LLM's reply in a dict so LangGraph can add it to the state.

    Returns:
        A dict {"messages": response}, where `response` is an AIMessage
        object (the LLM's reply). This is a partial state update: LangGraph
        appends this AIMessage to state["messages"].

        The AIMessage can be one of two kinds:
          - A final answer: response.content holds the text answer and
            response.tool_calls is empty -> the graph can stop.
          - A tool request: response.tool_calls is a list like
            [{"name": "triple", "args": {"num": 5}, "id": "..."}]
            -> the graph should go to tool_node next to run the tool.
    """

    # llm.invoke(...) sends the messages to OpenAI and waits for the reply.
    #   - {"role": "system", "content": SYSTEM_MESSAGE} is the system message
    #     written as a simple dict (LangChain converts it to a SystemMessage).
    #   - *state["messages"] "unpacks" the list: instead of putting the whole
    #     list as one item, it spreads each message out as its own item.
    #     e.g. [sys, *[m1, m2]]  ->  [sys, m1, m2]
    # The result, `response`, is an AIMessage object.
    response = llm.invoke([{"role": "system", "content": SYSTEM_MESSAGE}, *state["messages"]])

    # Return the update. Because MessagesState appends rather than replaces,
    # this adds the LLM's reply to the end of the conversation history.
    return {"messages": response}


# tool_node: an instance (object) of the ToolNode class, created with our
# list of tools.
#   - What it does: when the graph reaches this node, it reads the last
#     AIMessage, finds its tool_calls, runs each requested tool with the
#     given arguments (e.g. triple(num=5) -> 15.0), and wraps each result
#     in a ToolMessage.
#   - Returns: {"messages": [ToolMessage, ...]} — these are appended to the
#     state, and then the graph usually goes back to run_agent_reasoning so
#     the LLM can read the tool results and decide what to do next.
# Unlike run_agent_reasoning, we don't write this function ourselves —
# LangGraph provides it, we just configure it with our tools.
tool_node = ToolNode(tools)
