"""
main.py — builds the ReAct agent GRAPH and runs it.

BIG PICTURE
-----------
nodes.py defines the steps ("nodes"); this file connects them into a loop
("graph") and runs it on a question:

        START
          |
          v
    +--------------+   no tool calls    +-----+
    | agent_reason | -----------------> | END |
    +--------------+                    +-----+
          ^     |
          |     | tool calls requested
          |     v
        +---------+
        |   act   |   (runs the tools, then goes back to agent_reason)
        +---------+

The agent keeps going around the loop (reason -> act -> reason -> ...)
until the LLM replies with a final answer and no tool calls.
A picture of this graph is saved to flow.png.
"""

# load_dotenv: reads the ".env" file and loads API keys into environment
# variables so the LLM and search tool can authenticate.
from dotenv import load_dotenv

# HumanMessage: a LangChain message class that represents something the USER
# said. We use it to wrap the question we send to the agent.
from langchain_core.messages import HumanMessage

# From LangGraph:
#   - MessagesState: the shared state type, a dict like {"messages": [...]}.
#       New messages returned by nodes are appended to this list.
#   - StateGraph: the class used to BUILD a graph. You add nodes and edges to
#       it, then .compile() it into a runnable app.
#   - END: a special built-in name meaning "stop the graph here".
from langgraph.graph import MessagesState, StateGraph, END

# The two nodes we wrote in nodes.py:
#   - run_agent_reasoning: function that calls the LLM (the REASON step)
#   - tool_node: ToolNode object that runs requested tools (the ACT step)
from nodes import run_agent_reasoning, tool_node

# Load the variables from the .env file.
load_dotenv()

# define some constants
# These are plain strings (str) used as the NAMES of the nodes in the graph.
# Using constants instead of typing "agent_reason" everywhere avoids typos.
AGENT_REASON = "agent_reason"
ACT = 'act'
# LAST: an int. In Python, list[-1] means "the last item of the list".
# So state["messages"][LAST] is the most recent message in the conversation.
LAST = -1 # if the last message is tool calling, then call tool


def should_continue(state: MessagesState) -> str:
    """
    The ROUTER: decides where the graph goes after agent_reason.

    What it is:
        A regular Python function used as a "conditional edge" — LangGraph
        calls it after the agent_reason node finishes.

    Parameter:
        state (MessagesState): the current conversation, {"messages": [...]}.

    What it does:
        Looks at the last message (the LLM's latest reply, an AIMessage) and
        checks its .tool_calls list:
          - empty list  -> the LLM gave a final answer -> stop.
          - not empty   -> the LLM wants to use a tool  -> go run it.

    Returns:
        A string: END (stop the graph) or ACT (go to the tool node).
    """
    # `not []` is True in Python, so an empty tool_calls list means "finish".
    if not state["messages"][LAST].tool_calls:
        return END
    return ACT


# flow: a StateGraph object — an empty graph "blueprint" whose shared state
# has the shape of MessagesState ({"messages": [...]}).
flow = StateGraph(MessagesState)

# add_node(name, action): registers a step in the graph.
# Here the node named "agent_reason" will run run_agent_reasoning(state).
flow.add_node(AGENT_REASON,run_agent_reasoning)

# set_entry_point(name): the first node to run when the graph starts.
flow.set_entry_point(AGENT_REASON) # always start with agent reasoning

# Register the node named "act", which runs tool_node (executes the tools).
flow.add_node(ACT, tool_node)

# add_conditional_edges(from_node, router_function, mapping):
#   After AGENT_REASON finishes, call should_continue(state). Its return value
#   is looked up in the mapping dict to choose the next node:
#     END -> END  (stop)
#     ACT -> ACT  (go run the tools)
flow.add_conditional_edges(AGENT_REASON, should_continue,{
    END:END,
    ACT:ACT})

# add_edge(from_node, to_node): an UNconditional edge — after ACT finishes,
# ALWAYS go back to AGENT_REASON so the LLM can read the tool results.
# This edge is what creates the loop.
flow.add_edge(ACT, AGENT_REASON)

# compile(): checks the blueprint and turns it into a runnable app
# (a CompiledStateGraph object) that you can call with .invoke().
app = flow.compile()

# Draw the graph as a diagram and save it as flow.png in this folder.
#   - get_graph(): returns a drawable description of the graph.
#   - draw_mermaid_png(...): renders it as a PNG image (uses the Mermaid
#     diagram format; by default this calls an online rendering service).
app.get_graph().draw_mermaid_png(output_file_path="flow.png")


# This block runs only when you execute this file directly
# (e.g. `python main.py`), not when another file imports it.
if __name__ == "__main__":
    print("Hello ReAct LangGraph with Function Calling")

    # app.invoke(initial_state): runs the whole graph from start to END.
    #   - The initial state is {"messages": [HumanMessage(...)]}, i.e. the
    #     conversation starts with just the user's question.
    #   - Returns: the FINAL state, a dict {"messages": [...]} containing the
    #     full history: the question, every LLM reply, and every tool result.
    # For this question the agent will likely: search the web for the
    # temperature (TavilySearch), call triple, call triple again, then answer.
    res = app.invoke({"messages": [HumanMessage(content="What is the temperature in Apex? List it and then triple it twice")]})

    # The last message is the LLM's final answer (an AIMessage);
    # .content is its text.
    print(res["messages"][LAST].content)
