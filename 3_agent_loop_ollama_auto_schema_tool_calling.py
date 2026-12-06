# ============================================================================
# Script 3 of 4: raw Ollama SDK again, but Ollama WRITES the tool schemas for us
#
# Script 2 hand-wrote ~40 lines of JSON schema. Here we hand Ollama the Python
# functions themselves and it builds the schema from their signatures and
# docstrings, just like LangChain's @tool did in script 1.
# ============================================================================

# ============================================================================
# IMPORTS / SETUP
# ============================================================================
from dotenv import load_dotenv  # reads the .env file into environment variables
load_dotenv()  # Load environment variables from .env file (LangSmith keys turn on tracing)

# Same as script 2: no LangChain, just the raw Ollama SDK + LangSmith tracing.
from langsmith import traceable  # records function calls as LangSmith traces
import ollama  # official Ollama Python client: talks to the local Ollama server

MAX_ITERATIONS = 10  # safety limit on LLM calls
MODEL = "qwen3.5:2b"  # local model name as Ollama knows it

# =============================================================================
# KEY DIFFERENCE vs 2_agent_loop_raw_function_calling.py
# -----------------------------------------------------------------------------
# Script 2 hand-wrote a JSON schema (tools_for_llm = [{ "type": "function", ...}])
# for every tool.
#
# Here we pass the Python functions DIRECTLY to ollama.chat(tools=[...]).
# The Ollama SDK builds the JSON schema for us (ollama._utils.convert_function_to_tool):
#   - function name        -> "name"
#   - docstring summary    -> "description"
#   - type hints           -> parameter "type"  (str -> string, float -> number, ...)
#   - Google "Args:" block -> per-parameter "description"
#   - params w/o defaults  -> "required"
#
# This is the same idea as LangChain's @tool decorator, but done by Ollama.
# The trade-off: the docstring now IS the tool definition, so it MUST follow
# the Google docstring format (Args: / Returns:) or the parameter descriptions
# will be missing.
# =============================================================================


# --- Tools ---
# Difference 1: Google-style docstrings. In script 2 the docstrings were just
# comments for humans; here the LLM actually sees them (via the generated schema).
#
# Difference 1b: NO @traceable on the tool functions themselves.
# Ollama reads the function's signature to build the schema, and LangSmith's
# @traceable wrapper adds an extra `config` parameter to that signature, which
# would leak into the schema as a REQUIRED argument. So we keep the functions
# plain here and wrap them with traceable() only when we execute them (see tools_dict).

def get_product_price(product: str) -> float:  # `product: str` -> {"product": {"type": "string"}}
    """Look up the price of a product in the catalog.

    Args:
        product: The product name, e.g. 'laptop', 'headphones', 'keyboard'.

    Returns:
        The price of the product, or 0 if not found.
    """
    print(f"    >> Executing get_product_price(product='{product}')")  # shows when the tool really runs
    prices = {"laptop": 1299.99, "headphones": 149.95, "keyboard": 89.50}  # fake product catalog
    return prices.get(product, 0)  # Return 0 if product not found


def apply_discount(price: float, discount_tier: str) -> float:  # float -> "number", str -> "string"
    """Apply a discount tier to a price and return the final price.

    Available tiers: bronze (5%), silver (12%), gold (23%).

    Args:
        price: The original price.
        discount_tier: The discount tier: 'bronze', 'silver', or 'gold'.

    Returns:
        The discounted price, rounded to 2 decimal places.
    """
    print(f"    >> Executing apply_discount(price={price}, discount_tier={discount_tier})")
    discount_percentages = {"bronze": 5, "silver": 12, "gold": 23}  # tier -> % off
    discount = discount_percentages.get(discount_tier, 0)  # Default to 0% if tier not found
    return round(price * (1 - discount / 100), 2)  # e.g. 1299.99 gold -> 1000.99


# Difference 2: NO hand-written JSON schema.
# Script 2 had ~40 lines of `tools_for_llm = [{...}, {...}]`.
# Here the list of plain Python functions is all Ollama needs.
tools_for_llm = [get_product_price, apply_discount]

# Difference 3: the tool registry is built from the functions themselves
# (func.__name__), instead of typing the names a second time as in script 2.
# Tracing is applied here, on the copy we EXECUTE, not the copy Ollama inspects.
#   traceable(...)(t) is the same as putting @traceable(...) above `def t`,
#   but done afterwards, so the original function stays untouched.
# Result: {"get_product_price": <traced fn>, "apply_discount": <traced fn>}
tools_dict = {
    t.__name__: traceable(run_type="tool", name=t.__name__)(t)
    for t in tools_for_llm
}


# --- Helper: traced Ollama call ---
# Makes each LLM call show up in LangSmith as an "llm" run
@traceable(run_type="llm", name="Ollama LLM Call")
def ollama_chat_traced(messages):  # list of message dicts in -> Ollama ChatResponse out
    response = ollama.chat(
        model=MODEL,  # which local model
        messages=messages,  # the whole conversation so far
        # Difference 4: functions (callables), not dicts. Ollama converts them
        # to the same JSON schema format we wrote by hand in script 2.
        tools=tools_for_llm,
    )
    return response  # response.message is the model's reply


# --- Agent Loop (unchanged from script 2) ---
# Groups every LLM and tool call below under one parent trace in LangSmith
@traceable(name="Ollama Agent Loop with auto-schema tool calling")
def run_agent(question: str):  # question str in -> final answer str out (or None)
    print(f"Question: {question}")
    print("*** Agent is thinking... ***")

    # The conversation as plain dicts (Ollama's format). Re-sent in full every call.
    messages = [
        {
            "role": "system",  # the rules
            "content": (
                "You are a helpful shopping assistant. "
                "You have access to a product catalog tool "
                "and a discount tool.\n\n"
                "STRICT RULES — you must follow these exactly:\n"
                "1. NEVER guess or assume any product price. "
                "You MUST call get_product_price first to get the real price.\n"
                "2. Only call apply_discount AFTER you have received "
                "a price from get_product_price. Pass the exact price "
                "returned by get_product_price — do NOT pass a made-up number.\n"
                "3. NEVER calculate discounts yourself using math. "
                "Always use the apply_discount tool.\n"
                "4. If the user does not specify a discount tier, "
                "ask them which tier to use — do NOT assume one."
            ),
        },
        {"role": "user", "content": question},  # the question
    ]

    for iteration in range(1, MAX_ITERATIONS + 1):  # start of the ReAct loop
        print(f"\n--- Iteration {iteration} ---")

        response = ollama_chat_traced(messages)  # REASON: one LLM call
        ai_message = response.message  # .content (text) and/or .tool_calls
        tool_calls = ai_message.tool_calls  # None/empty when the model answered in text

        # No tool calls -> the agent is done
        if not tool_calls:
            print("Agent has finished processing the question.")
            print(f"Final Answer: {ai_message.content}")
            return ai_message.content

        # Process only the FIRST tool call - force one tool call per iteration
        tool_call = tool_calls[0]
        tool_name = tool_call.function.name  # e.g. "apply_discount"
        tool_args = tool_call.function.arguments  # dict, e.g. {"price": 1299.99, "discount_tier": "gold"}
        print(f"Tool Call: {tool_name} with args: {tool_args}")

        tool_to_use = tools_dict.get(tool_name)  # the TRACED copy of the function
        if tool_to_use is None:  # the model invented a tool that doesn't exist
            raise ValueError(f"Tool '{tool_name}' not found in tools_dict.")

        observation = tool_to_use(**tool_args)  # ACT: dict -> keyword arguments -> run it
        print(f"  [Tool Result] {observation}")

        # OBSERVE: add the AI's tool request and the tool's result to the history
        messages.append(ai_message)
        messages.append({"role": "tool", "content": str(observation)})

    # Only reached if the loop ran MAX_ITERATIONS times without a final answer
    print("Agent reached maximum iterations without providing a final answer.")
    return None


# ============================================================================
# MAIN: runs only when you execute this file directly
# ============================================================================
if __name__ == "__main__":
    # Optional: print the schema Ollama generated, to compare with the
    # hand-written tools_for_llm in script 2.
    # convert_function_to_tool is the internal helper ollama.chat() uses on
    # callables (the leading "_" in _utils means it's private and may change).
    from ollama._utils import convert_function_to_tool
    for t in tools_for_llm:
        # model_dump_json: Pydantic object -> pretty JSON text; exclude_none hides empty fields
        print(convert_function_to_tool(t).model_dump_json(indent=2, exclude_none=True))
    print()

    print("Hello Ollama Agent (auto-generated tool schema from Google docstrings)!")
    print()
    result = run_agent("What is the price of a laptop with a gold discount?")
