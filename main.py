"""
main.py — builds the REFLEXION agent GRAPH and runs it.

BIG PICTURE
-----------
A Reflexion agent improves its own answer in a loop instead of answering once:

        START
          |
          v
    +-----------+
    | draft     |   write a first answer + critique it (what's missing/extra)
    +-----------+   + suggest search queries to fill the gaps
          |
          v
    +-----------+
    | execute   |   run those search queries (tools)
    | tools     |
    +-----------+
          |
          v
    +-----------+   not done yet
    | revise    | ----------------> back to "execute tools"
    +-----------+
          |  max iterations reached
          v
         END

Where each piece comes from:
    - draft          -> draft_node, runs first_responder (chains.py)
    - execute tools  -> execute_tools, runs the web searches (tool_executor.py)
    - revise         -> revise_node, runs revisor (chains.py)
    - the decision after "revise" -> event_loop (below)

Every node reads the shared state {"messages": [...]} and ADDS new messages
to it, so each step can see everything that happened before.
"""

# Literal: a type hint from Python's built-in typing module.
# Literal["a", "b"] means "the value is exactly "a" or exactly "b"".
# Used below to declare which nodes event_loop can send the graph to.
from typing import Literal

# Message classes from LangChain:
#   - AIMessage: a reply from the LLM. Its .tool_calls list holds the
#       structured AnswerQuestion / ReviseAnswer data.
#   - ToolMessage: the RESULT of running a tool (here: search results).
#       Counting these tells us how many search rounds have happened.
from langchain_core.messages import AIMessage, ToolMessage

# From LangGraph:
#   - START / END: special built-in node names meaning "the graph begins
#       here" and "stop the graph here".
#   - StateGraph: the class used to BUILD a graph. You add nodes and edges to
#       it, then .compile() it into a runnable app.
#   - MessagesState: the shared state type, a dict like {"messages": [...]}.
#       New messages returned by nodes are appended to this list.
from langgraph.graph import END, START, StateGraph, MessagesState

# Our two LLM chains from chains.py:
#   - first_responder: writes the first draft (AnswerQuestion format)
#   - revisor:         rewrites the draft (ReviseAnswer format)
from chains import revisor, first_responder

# execute_tools: a ToolNode from tool_executor.py that runs the search
# queries the LLM asked for and returns the results as ToolMessages.
from tool_executor import execute_tools

# MAX_ITERATIONS: an int, the limit used by event_loop to stop the loop.
# Note: event_loop stops only when the search count is GREATER than this,
# so with 2 the searches run 3 times and the answer is revised 3 times.
MAX_ITERATIONS = 2

# draft_node: the "draft" NODE — the first step of the graph.
#   Parameter: state (MessagesState) — at this point it holds only the
#     user's question.
#   What it does: runs first_responder on the conversation so far.
#   Returns: {"messages": [response]} — LangGraph APPENDS this AIMessage
#     (the first draft, with its critique and search queries in .tool_calls)
#     to the state.
def draft_node(state: MessagesState):
    """Draft the initial response."""
    response = first_responder.invoke({"messages": state["messages"]})
    return {"messages": [response]}

# revise_node: the "revise" NODE.
#   Parameter: state (MessagesState) — the full history: question, earlier
#     draft(s) and the search results (ToolMessages).
#   What it does: runs revisor, which rewrites the answer using the critique
#     and the new information, adds citations, and asks for new searches.
#   Returns: {"messages": [response]} — the revised AIMessage (ReviseAnswer
#     in .tool_calls), appended to the state.
def revise_node(state: MessagesState):
    """Revise the answer based on tool results."""
    response = revisor.invoke({"messages": state["messages"]})
    return {"messages": [response]}

# event_loop: the ROUTER — decides where the graph goes after "revise".
#   A regular function used as a "conditional edge": LangGraph calls it
#   after revise_node finishes.
#   Parameter: state (MessagesState) — the full history.
#   Returns: a string — "execute_tools" (search again and revise again) or
#     END (stop). The Literal[...] hint lists these two options.
def event_loop(state: MessagesState) -> Literal["execute_tools", END]:
    """Determine whether to continue or end based on iteration count."""
    # Count the ToolMessages in the history. execute_tools adds one per
    # search round, so this is "how many times have we searched so far".
    # isinstance(item, ToolMessage) is True/False; sum() counts the Trues.
    count_tool_visits = sum(
        isinstance(item, ToolMessage) for item in state["messages"]
    )
    num_iterations = count_tool_visits
    # Over the limit -> stop; otherwise loop back for another search round.
    if num_iterations > MAX_ITERATIONS:
        return END
    return "execute_tools"

# builder: a StateGraph object — an empty graph "blueprint" whose shared
# state has the shape of MessagesState ({"messages": [...]}).
builder = StateGraph(MessagesState)

# add_node(name, action): registers a step in the graph under a name.
builder.add_node("draft",draft_node)
builder.add_node("execute_tools", execute_tools)
builder.add_node("revise", revise_node)

# add_edge(from_node, to_node): an UNconditional edge — always go from one
# node to the next. This builds: START -> draft -> execute_tools -> revise.
builder.add_edge(START,"draft")
builder.add_edge("draft","execute_tools")
builder.add_edge("execute_tools","revise")

# add_conditional_edges(from_node, router_function, possible_destinations):
#   After "revise" finishes, call event_loop(state) and go to the node it
#   returns. The list tells LangGraph (and the diagram) the possible targets.
#   Going back to "execute_tools" is what creates the LOOP.
builder.add_conditional_edges("revise",event_loop,["execute_tools", END])

# compile(): checks the blueprint and turns it into a runnable app
# (a CompiledStateGraph object) that you can call with .invoke().
graph = builder.compile()

# Print the graph as Mermaid diagram text. Paste it into https://mermaid.live
# to see the picture.
print(graph.get_graph().draw_mermaid())

# graph.invoke(initial_state): runs the whole graph from START to END.
#   - The initial state holds one message: the user's question. A plain dict
#       {"role": "user", "content": ...} works too — LangGraph converts it
#       into a HumanMessage.
#   - Returns: the FINAL state, a dict {"messages": [...]} with the full
#       history: question, every draft/revision, and every search result.
# Note: this code is at the top level, NOT inside `if __name__ == "__main__":`,
# so the whole agent also runs if another file imports main.py.
res = graph.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "Write about AI/data science consultant roles in the US, list which companies are the major players and their hiring preferance.",
            }
        ]
    }
)
# Extract the final answer from the last message with tool calls
# res["messages"][-1]: the last message, i.e. the final revision (an AIMessage).
last_message = res["messages"][-1]
# The answer text is not in .content: it is inside the ReviseAnswer tool
# call, at .tool_calls[0]["args"]["answer"]. Check first that it really is
# an AIMessage with tool calls, to avoid an error.
if isinstance(last_message, AIMessage) and last_message.tool_calls:
    print(last_message.tool_calls[0]["args"]['answer'])
# Print the full final state (every message) — useful for debugging.
print(res)








# This block runs only when you execute this file directly
# (e.g. `python main.py`), not when another file imports it.
# It prints this line AFTER the agent above has already finished.
if __name__ == "__main__":
    print("Hello from Reflexion Agent")
