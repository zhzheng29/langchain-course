"""
chains.py — builds the PROMPTS + LLM "chains" used by the Reflexion agent.

BIG PICTURE
-----------
A "chain" in LangChain is a pipeline of steps joined with the | operator:

    prompt  |  llm  |  parser
    (fill in    (call     (turn the LLM's reply
     messages)   the model) into Python objects)

This file builds the two ACTOR chains of the Reflexion agent. Both write an
answer, critique it, and suggest search queries:

    first_responder = prompt (+ "write a ~250 word answer") | llm -> AnswerQuestion
    revisor         = prompt (+ "revise with new info")     | llm -> ReviseAnswer

Building blocks used by both:
    - llm                      -> the chat model
    - actor_prompt_template    -> the shared instructions sent to the model
    - parser / parser_pydantic -> read the model's structured reply

The reply structures (AnswerQuestion, ReviseAnswer) are defined in schemas.py.
main.py imports first_responder and revisor from here and runs them as the
"draft" and "revise" nodes of the LangGraph graph.
"""

# datetime: Python's built-in module for dates and times. Used below to put
# the current time into the prompt, so the LLM knows "today" when it researches.
import datetime


# load_dotenv: reads the ".env" file and loads API keys (e.g. OPENAI_API_KEY)
# into environment variables, so ChatOpenAI can authenticate.
from dotenv import load_dotenv

# Load the .env file NOW — before the LangChain imports below — so the keys
# are already available when those libraries start up.
load_dotenv()

# Output parsers: they read the LLM's TOOL CALLS and turn them into Python data.
# (We use "tool calling" as a trick to force the LLM to reply in a fixed
# structure: we give it a "tool" whose arguments ARE our answer format.)
#   - JsonOutputToolsParser: returns the tool calls as plain Python dicts,
#       e.g. [{"type": "AnswerQuestion", "args": {"answer": "...", ...}}].
#   - PydanticToolsParser: returns them as Pydantic objects,
#       e.g. [AnswerQuestion(answer="...", ...)].
#       Pydantic also VALIDATES the data — it raises an error if a field is
#       missing or has the wrong type.
from langchain_core.output_parsers.openai_tools import (
    JsonOutputToolsParser,
    PydanticToolsParser,
)

# HumanMessage: a LangChain message class that represents something the USER
# said. Used to wrap the question we send into the chain.
from langchain_core.messages import HumanMessage

# Prompt building blocks:
#   - ChatPromptTemplate: a reusable prompt made of messages, with
#       {placeholders} that get filled in when the chain runs.
#   - MessagesPlaceholder: a slot inside the prompt where a whole LIST of
#       messages (e.g. the conversation history) is inserted at run time.
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# ChatOpenAI: a LangChain class that wraps OpenAI's chat models.
# Creating a ChatOpenAI object gives you something you can .invoke() with
# messages, and it returns an AIMessage (the model's reply).
from langchain_openai import ChatOpenAI

# Our Pydantic classes from schemas.py, describing the shape of the reply:
#   - AnswerQuestion: answer + reflection + search_queries (first draft)
#   - ReviseAnswer:   the same fields + references (revised draft)
from schemas import AnswerQuestion, ReviseAnswer

# llm: the chat model the agent "thinks" with.
#   model="...": which OpenAI model to use (must be a model name your
#   OpenAI account can access, or the call will fail).
llm = ChatOpenAI(model="gpt-6.2-sol")

# parser: a JsonOutputToolsParser object.
#   Turns the LLM's tool calls into a list of plain dicts.
#   return_id=True: also keeps each tool call's "id" in the dict. That id is
#   needed later to send tool results back to the LLM, matched to its call.
parser = JsonOutputToolsParser(return_id=True)

# parser_pydantic: a PydanticToolsParser object.
#   Turns the LLM's tool calls into AnswerQuestion objects, so you can write
#   result.answer, result.reflection.missing, result.search_queries, ...
#   tools=[AnswerQuestion]: the classes it is allowed to build.
parser_pydantic = PydanticToolsParser(tools=[AnswerQuestion])

# actor_prompt_template: a ChatPromptTemplate object — the ACTOR's prompt.
# ChatPromptTemplate.from_messages([...]) builds it from a list of messages,
# in this order:
#   1. ("system", "...")  — the main instructions. Two {placeholders}:
#        {time}              -> filled automatically by .partial() below
#        {first_instruction} -> filled in below with a different instruction
#                               for each chain (lets us reuse this same
#                               prompt for the first draft AND the revision)
#   2. MessagesPlaceholder("messages") — the conversation so far (the user's
#        question, earlier drafts, search results) is inserted here.
#   3. ("system", "...")  — a final reminder to reply in the required format.
#
# .partial(time=...): fills in {time} ahead of time, so callers don't have
#   to pass it. Because it's a lambda (a small function), it runs fresh on
#   every call — the time is always current, not frozen at import time.
#
# Returns: a prompt you can .invoke({"first_instruction": ..., "messages": [...]})
#   to get the full list of messages to send to the LLM.
actor_prompt_template = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are expert researcher.
Current time: {time}

1. {first_instruction}
2. Reflect and critique your answer. Be severe to maximize improvement.
3. Recommend search queries to research information and improve your answer.""",
        ),
        MessagesPlaceholder(variable_name="messages"),
        ("system", "Answer the user's question above using the required format."),
    ]
).partial(
    time=lambda: datetime.datetime.now().isoformat(),
)

# first_responder_prompt_template: a copy of actor_prompt_template with
# {first_instruction} filled in, for writing the FIRST draft.
# .partial() returns a NEW prompt; actor_prompt_template itself is unchanged,
# so it can be reused for the revisor below. Only {messages} is left to fill.
first_responder_prompt_template = actor_prompt_template.partial(
    first_instruction="Provide a detailed ~250 word answer."
)

# first_responder: the FIRST chain of the agent (prompt | llm).
#   - llm.bind_tools(tools=[AnswerQuestion], ...): returns a NEW model object
#       that sends the AnswerQuestion schema to OpenAI as a tool.
#   - tool_choice="AnswerQuestion": FORCES the model to call that tool, so it
#       always replies in the AnswerQuestion structure (never plain text).
# Returns (when invoked): an AIMessage whose .tool_calls holds the answer,
#   reflection and search_queries. No parser is attached here, so the result
#   stays a message — handy for adding it to a LangGraph message list.
first_responder = first_responder_prompt_template | llm.bind_tools(
    tools=[AnswerQuestion], tool_choice="AnswerQuestion"
)

# revise_instructions: a plain multi-line string (str) used as the
# {first_instruction} for the REVISION step. It tells the LLM to:
#   - use its earlier critique to ADD missing information,
#   - back up claims with numbered citations [1], [2], ... and a
#     "References" list of URLs at the end,
#   - use the critique to REMOVE superfluous parts and stay under 250 words.
revise_instructions = """Revise your previous answer using the new information.
    - You should use the previous critique to add important information to your answer.
        - You MUST include numerical citations in your revised answer to ensure it can be verified.
        - Add a "References" section to the bottom of your answer (which does not count towards the word limit). In form of:
            - [1] https://example.com
            - [2] https://example.com
    - You should use the previous critique to remove superfluous information from your answer and make SURE it is not more than 250 words.
"""

# revisor: the REVISION chain (prompt | llm), built the same way as
# first_responder but with:
#   - first_instruction=revise_instructions (revise instead of first draft)
#   - tools=[ReviseAnswer], tool_choice="ReviseAnswer": forces the reply into
#       the ReviseAnswer structure (answer + reflection + search_queries +
#       references).
# Used by revise_node in main.py. There, its {messages} contains the whole
# history: the question, the previous draft(s), and the search results, so
# it can improve the answer.
# Returns (when invoked): an AIMessage with a ReviseAnswer tool call.
revisor = actor_prompt_template.partial(
    first_instruction=revise_instructions
) | llm.bind_tools(tools=[ReviseAnswer], tool_choice="ReviseAnswer")


# This block runs only when you execute this file directly
# (e.g. `python chains.py`), not when another file imports it.
# It is a quick TEST of the first-draft step on its own.
if __name__ == "__main__":
    # human_message: the user's question, wrapped as a HumanMessage.
    # Note: the two strings are glued together with no space, so the LLM sees
    # "...list which companiesare the major players...".
    human_message = HumanMessage(
        content="Write about AI/data science consultant roles in the US, list which companies"
        "are the major players and their hiring preferance."
    )
    # chain: prompt | llm (forced to use AnswerQuestion) | parser_pydantic.
    # Same as first_responder, plus a parser at the end, so the result is an
    # easy-to-read Python object instead of a raw AIMessage.
    chain = (
        first_responder_prompt_template
        | llm.bind_tools(tools=[AnswerQuestion], tool_choice="AnswerQuestion")
        | parser_pydantic
    )

    # chain.invoke(...): runs the chain. We only pass "messages", because
    # {time} and {first_instruction} were already filled by .partial().
    # Returns: a list of AnswerQuestion objects (one per tool call — normally
    #   just one), e.g. [AnswerQuestion(answer="...", reflection=..., ...)].
    res = chain.invoke(input={"messages": [human_message]})
    print(res)
