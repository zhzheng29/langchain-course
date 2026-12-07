"""
chains.py — builds the two LLM "chains" used by the reflection agent.

BIG PICTURE
-----------
A reflection agent improves its answer by critiquing itself in a loop:

    user request
         |
         v
    +----------------+        tweet         +---------------+
    | generate_chain | -------------------> | reflect_chain |
    |  (the WRITER)  | <------------------- |  (the CRITIC) |
    +----------------+   critique / tips    +---------------+

  - generate_chain writes a tweet (or rewrites it after getting critique).
  - reflect_chain grades the tweet and suggests improvements.

This file only DEFINES the two chains. main.py wires them into a LangGraph
loop and decides when to stop.

A "chain" here is:   prompt template  |  LLM
The "|" (pipe) means: fill in the prompt first, then send the result to the LLM.
"""

# From langchain_core.prompts (LangChain's core library, prompts module):
#   - ChatPromptTemplate: a CLASS for building a reusable chat prompt, i.e. a
#       list of messages (system / human / ai) with blanks to fill in later.
#   - MessagesPlaceholder: a CLASS that marks a spot in the prompt where a
#       whole LIST of messages (e.g. the conversation so far) will be inserted
#       when the prompt is used.
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# ChatOpenAI: a CLASS from the langchain_openai package (LangChain's OpenAI
# integration). An instance of it is a chat model object that sends messages
# to OpenAI's API and returns the reply as an AIMessage.
# Creating it needs OPENAI_API_KEY in the environment — that's why main.py
# calls load_dotenv() BEFORE it imports this file.
from langchain_openai import ChatOpenAI


# ---------------------------------------------------------------------------
# 1) The CRITIC prompt
# ---------------------------------------------------------------------------
# reflection_prompt: a ChatPromptTemplate object.
#
# ChatPromptTemplate.from_messages(...) is a "class method" (called on the
# class itself, not an instance) that builds a template from a list. Each item
# in the list is either:
#   - a tuple (role, text), e.g. ("system", "...") -> one fixed message, or
#   - a MessagesPlaceholder -> a slot filled with a list of messages later.
reflection_prompt = ChatPromptTemplate.from_messages(
    [
        # A ("system", text) tuple becomes a SystemMessage: instructions that
        # set the LLM's role and behavior. Here it plays a tweet CRITIC.
        # Note: Python glues strings written next to each other into one
        # string (no "+" needed) — so each piece after the first starts with
        # a space, otherwise the sentences would run together.
        (
            "system",
            "You are a viral twitter influencer grading a tweet. Generate critique and recommendations for the user's tweet."
            " Always provide detailed recommendations, including requests for length, virality, style, etc.",
        ),
        # The conversation goes here. When you run the chain you must pass a
        # dict with the key "messages", e.g. {"messages": [HumanMessage(...)]},
        # because variable_name="messages".
        MessagesPlaceholder(variable_name="messages"),
    ]
)


# ---------------------------------------------------------------------------
# 2) The WRITER prompt
# ---------------------------------------------------------------------------
# generation_prompt: also a ChatPromptTemplate object, built the same way.
# The only difference is the system message: this one plays the tweet WRITER
# and is told to revise its tweet when it receives critique.
generation_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a twitter techie influencer assistant tasked with writing excellent twitter posts."
            " Generate the best twitter post possible for the user's request."
            " If the user provides critique, respond with a revised version of your previous attempts.",
        ),
        # Same slot as above: the conversation so far (the request, earlier
        # drafts and critiques) gets inserted here.
        MessagesPlaceholder(variable_name="messages"),
    ]
)


# ---------------------------------------------------------------------------
# 3) The LLM and the two chains
# ---------------------------------------------------------------------------
# llm: a ChatOpenAI object (an instance of the ChatOpenAI class).
# model="..." picks which OpenAI model to call. Both chains share this one LLM.
llm = ChatOpenAI(model="gpt-6.2-sol")

# The "|" operator comes from LCEL (LangChain Expression Language).
# prompt | llm creates a RunnableSequence object: a pipeline that
#   1. takes your input dict, e.g. {"messages": [...]},
#   2. fills the prompt template -> a list of messages,
#   3. sends those messages to the llm -> returns an AIMessage.
# You run it with .invoke(...), e.g.:
#     generate_chain.invoke({"messages": [HumanMessage(content="...")]})
generate_chain = generation_prompt | llm  # WRITER: produces/revises the tweet
reflect_chain = reflection_prompt | llm  # CRITIC: produces the critique
