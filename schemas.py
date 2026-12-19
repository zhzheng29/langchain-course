"""
schemas.py — defines the SHAPE of the data we want the LLM to return.

BIG PICTURE
-----------
Instead of letting the LLM reply with free text, we describe the exact
structure we want as Python classes (Pydantic models). These classes are
given to the LLM as a "tool", so it fills in every field:

    AnswerQuestion
    ├── answer          (str)        the ~250 word answer
    ├── reflection      (Reflection) a self-critique:
    │     ├── missing      (str)       what the answer lacks
    │     └── superfluous  (str)       what the answer has too much of
    └── search_queries  (list[str])  1-3 searches to improve the answer

    ReviseAnswer        (everything in AnswerQuestion, PLUS:)
    └── references      (list[str])  citation URLs backing the revised answer

chains.py imports both:
    - AnswerQuestion -> the format for the FIRST draft (first_responder)
    - ReviseAnswer   -> the format for each REVISED draft (revisor)
"""

# List: a type hint from Python's built-in typing module.
# List[str] means "a list of strings", e.g. ["query 1", "query 2"].
from typing import List

# From Pydantic (a data-validation library):
#   - BaseModel: the parent class for data models. A class that inherits
#       from it gets automatic validation: creating it with a missing field
#       or a wrong type raises an error.
#   - Field: adds extra info to a field — here a "description".
#       The descriptions are SENT TO THE LLM, so they act as instructions
#       for what to write in each field. Keep them clear.
from pydantic import BaseModel, Field


# Reflection: a Pydantic model holding the LLM's critique of its own answer.
# It is used as a field inside AnswerQuestion (a model inside a model).
class Reflection(BaseModel):
    # missing (str): what important information the answer leaves out.
    missing: str = Field(description="Critique of what is missing.")
    # superfluous (str): what in the answer is unnecessary or off-topic.
    superfluous: str = Field(description="Critique of what is superfluous")


# AnswerQuestion: the full structured reply we want from the actor LLM.
# The class name becomes the tool's name, and the docstring below
# ("Answer the question") becomes the tool's description for the LLM.
class AnswerQuestion(BaseModel):
    """Answer the question"""

    # answer (str): the detailed answer text.
    answer: str = Field(description="~250 word detailed answer to the question.")
    # reflection (Reflection): the self-critique, using the class above.
    reflection: Reflection = Field(description="Your reflection on the initial answer.")
    # search_queries (List[str]): 1-3 web searches the agent will run next to
    # fix the weaknesses found in the reflection.
    # Note: the two strings below are glued together (the \ continues the
    # line), so the description becomes "...the critiqueof your current
    # answer" — no space between "critique" and "of".
    search_queries: List[str] = Field(
        description="1-3 search queries for researching improvements to address the critique"
        "of your current answer"
    )


# ReviseAnswer: the structured reply for the REVISION step.
# `class ReviseAnswer(AnswerQuestion)` means it INHERITS from AnswerQuestion:
# it automatically has answer, reflection and search_queries, and adds one
# more field below. So a revised answer can also critique itself again and
# ask for more searches — that is what lets the Reflexion loop repeat.
# Its docstring becomes the tool's description for the LLM.
class ReviseAnswer(AnswerQuestion):
    """Revise your original answer to your question."""

    # references (List[str]): the sources (URLs) the revised answer cites,
    # e.g. ["[1] https://...", "[2] https://..."].
    references: List[str] = Field(
        description="Citations motivating your updated answer."
    )
