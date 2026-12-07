"""
main.py — builds the REFLECTION agent graph and runs it on a tweet.

BIG PICTURE
-----------
chains.py defines a WRITER (generate_chain) and a CRITIC (reflect_chain).
This file connects them into a loop ("graph") with LangGraph:

        START
          |
          v
    +----------+   more than 6 messages   +-----+
    | generate | -----------------------> | END |
    +----------+                          +-----+
        ^    |
        |    | otherwise
        |    v
    +----------+
    | reflect  |   (critiques the tweet, then goes back to generate)
    +----------+

Each trip around the loop adds 2 messages (a draft + a critique), so the
"> 6 messages" rule stops it after about 3 rounds of revision.
"""

# From Python's built-in typing module:
#   - TypedDict: lets you describe a dict with fixed keys and value types.
#       We use it to describe the graph's shared STATE.
#   - Annotated: attaches extra info to a type. LangGraph reads that extra
#       info to know HOW to update a key (see add_messages below).
from typing import Annotated, TypedDict

# load_dotenv (from the python-dotenv package): reads the ".env" file and puts
# its values (like OPENAI_API_KEY) into environment variables.
from dotenv import load_dotenv

# IMPORTANT: this must run BEFORE "from chains import ..." below.
# chains.py creates ChatOpenAI as soon as it's imported, and that needs the
# API key to already be loaded — otherwise you get "Missing credentials".
load_dotenv()

# From langchain_core.messages (LangChain's message classes):
#   - BaseMessage: the parent class of every chat message (HumanMessage,
#       AIMessage, SystemMessage, ...). Used here only as a type hint.
#   - HumanMessage: a message that represents the USER speaking.
from langchain_core.messages import BaseMessage, HumanMessage

# From langgraph.graph:
#   - StateGraph: the class used to BUILD a graph. You add nodes and edges,
#       then .compile() it into a runnable app.
#   - END: a special built-in node name meaning "stop the graph here".
from langgraph.graph import END, StateGraph

# add_messages (from langgraph.graph.message): a "reducer" function. It tells
# LangGraph: when a node returns {"messages": [...]}, APPEND those messages to
# the existing list instead of replacing the whole list.
from langgraph.graph.message import add_messages

# Our two chains from chains.py (each is a RunnableSequence: prompt | llm).
from chains import generate_chain, reflect_chain


class MessageGraph(TypedDict):
    """
    The graph's STATE: the data every node reads and updates.

    It's a dict with one key:
        messages: a list of BaseMessage objects (the whole conversation).
            Annotated[..., add_messages] means new messages get APPENDED.

    (Despite the name, this is our own class, not LangGraph's old
    MessageGraph class — that one is deprecated.)
    """

    messages: Annotated[list[BaseMessage], add_messages]


# Node names (plain strings). Constants avoid typos when we reuse them below.
REFLECT = "reflect"
GENERATE = "generate"


def generation_node(state: MessageGraph):
    """
    The WRITER node.

    Sends the conversation so far to generate_chain, which returns an
    AIMessage containing a new (or revised) tweet.

    Returns a dict {"messages": [AIMessage]}. Because of add_messages,
    LangGraph appends this message to state["messages"].
    """
    return {"messages": [generate_chain.invoke({"messages": state["messages"]})]}


def reflection_node(state: MessageGraph):
    """
    The CRITIC node.

    Sends the conversation to reflect_chain, which returns an AIMessage with
    critique. We re-wrap that text as a HumanMessage — so to the writer it
    looks like the USER is giving feedback, and it will revise the tweet.
    """
    res = reflect_chain.invoke({"messages": state["messages"]})
    return {"messages": [HumanMessage(content=res.content)]}


# builder: a StateGraph object. state_schema tells it what the state looks like.
builder = StateGraph(state_schema=MessageGraph)

# .add_node(name, function): register a step in the graph.
builder.add_node(GENERATE, generation_node)
builder.add_node(REFLECT, reflection_node)

# .set_entry_point(name): the first node to run after START.
builder.set_entry_point(GENERATE)


def should_continue(state: MessageGraph):
    """
    The ROUTER: runs after the generate node and picks where to go next.

    Returns END (stop) once the conversation has more than 6 messages,
    otherwise REFLECT (send the tweet to the critic).
    """
    if len(state["messages"]) > 6:
        return END
    return REFLECT


# .add_conditional_edges(source, router, path_map): after GENERATE, call
# should_continue to decide the next node.
# The path_map dict {router's return value: node name} lists every possible
# destination. LangGraph needs it to DRAW the graph correctly — without it,
# the diagram only showed "generate --> __end__" and the reflect edge was missing.
builder.add_conditional_edges(
    GENERATE, should_continue, {END: END, REFLECT: REFLECT}
)

# .add_edge(a, b): a fixed edge — after REFLECT, always go back to GENERATE.
builder.add_edge(REFLECT, GENERATE)

# .compile(): turns the builder into a runnable graph object (CompiledStateGraph).
graph = builder.compile()

# .get_graph() returns a drawable description of the graph.
# .draw_mermaid() gives text you can paste into https://mermaid.live
print(graph.get_graph().draw_mermaid())

# .print_ascii() draws the graph in the terminal, but needs the optional
# "grandalf" package. Install it with:  uv add grandalf
try:
    graph.get_graph().print_ascii()
except ImportError:
    print("(Skipping ASCII drawing: run `uv add grandalf` to enable it.)")


if __name__ == "__main__":
    print("Hello LangGraph")

    # inputs: the starting state — a dict matching MessageGraph, with one
    # HumanMessage holding the user's request (the tweet to improve).
    inputs = {
        "messages": [
            HumanMessage(
                content="""Make this tweet better:"
                                    @LangChainAI
            — newly Tool Calling feature is seriously underrated.

            After a long wait, it's  here- making the implementation of agents across different models with function calling - super easy.

            Made a video covering their newest blog post

                                  """
            )
        ]
    }

    # .invoke(inputs): runs the whole loop until END and returns the FINAL
    # state — a dict {"messages": [...]} holding the full conversation
    # (request, drafts and critiques).
    response = graph.invoke(inputs)
    print(response)
