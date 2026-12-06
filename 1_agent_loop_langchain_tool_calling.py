# ============================================================================
# Script 1 of 4: an agent loop written BY HAND, using LangChain tool calling
#
# create_agent() (search-agent branch) hides the loop. Here we write it ourselves:
#   1. send the messages to the LLM
#   2. if the LLM asked for a tool -> run it, add the result to the messages, repeat
#   3. if not -> its reply is the final answer
# Scripts 2-4 strip away LangChain piece by piece to show what each part does.
# ============================================================================

# ============================================================================
# IMPORTS / SETUP
# ============================================================================
from dotenv import load_dotenv  # reads the .env file into environment variables
from langsmith.types import Agent  # (unused in this script)
load_dotenv()  # Load environment variables from .env file (LangSmith keys turn on tracing)

# init_chat_model: one function to create a chat model from ANY provider,
# chosen by a "provider:model" string (here "ollama:qwen3.5:2b")
from langchain.chat_models import init_chat_model
from langchain.tools import tool # turn python functions into tools agent can call
# The three message types this loop uses:
#   SystemMessage -> instructions/rules for the model (role = system)
#   HumanMessage  -> the user's question (role = user)
#   ToolMessage   -> a tool's result, sent back to the model (role = tool)
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
# @traceable: records a function call (inputs, outputs, timing) as a LangSmith trace
from langsmith import traceable

MAX_ITERATIONS = 10  # safety limit: stop after 10 LLM calls so a confused model can't loop forever
MODEL = "qwen3.5:2b"  # small local model run by Ollama (`ollama pull qwen3.5:2b` first)

# --- Tools (LangChain @tool decorator) ---
# @tool wraps each function in a Tool object with:
#   .name        -> the function name ("get_product_price")
#   .description -> the docstring (the LLM reads this to decide when to use it)
#   .args        -> a JSON schema built from the type hints (product: str, ...)
#   .invoke(dict)-> runs the function with the arguments in the dict
@tool
def get_product_price(product: str) -> float:
    """
    Get the price of a product.
    """
    print(f"    >>Excuting get_product_price(product='{product}'")  # shows when the tool really runs
    prices = {"laptop": 1299.99, "headphones": 149.95, "keyboard": 89.50}  # fake product catalog
    return prices.get(product, 0)  # Return 0 if product not found

@tool
def apply_discount(price: float, discount_tier: str) -> float:
    """
    Apply a discount to a price and return the discounted price.
    Avialable tiers: bronze: 5%, silver: 12%, gold: 23%
    """
    print(f"    >>Excuting apply_discount(price={price}, discount_tier={discount_tier})")
    discount_percentages = {"bronze": 5, "silver": 12, "gold": 23}  # tier -> % off
    discount = discount_percentages.get(discount_tier, 0)  # Default to 0% if tier not found

    # e.g. 1299.99 * (1 - 23/100) = 1000.99
    return round(price * (1 - discount / 100),2)  # Return discounted price rounded to 2 decimal places

# --- Agent Loop ---
# @traceable groups everything inside run_agent (each LLM call and tool call)
# under ONE parent trace in LangSmith with this name.
@traceable(name="Agent Loop with LangChain Tool Calling")
def run_agent(question: str):  # question str in -> final answer str out (or None)
    tools = [get_product_price, apply_discount]  # the tools the LLM may use
    # Lookup table: tool name -> Tool object, so we can find the tool the LLM asks for by name.
    #   {"get_product_price": <Tool>, "apply_discount": <Tool>}
    tools_dict = {t.name: t for t in tools}

    # Create the chat model. temperature=0 -> least random, most repeatable output.
    llm = init_chat_model(model=f"ollama:{MODEL}", temperature=0)
    # bind_tools sends the tools' JSON schemas along with EVERY call, so the model knows
    # they exist and can reply with a structured "tool call" instead of plain text.
    llm_with_tools = llm.bind_tools(tools)

    print(f"Question: {question}")
    print("*** Agent is thinking... ***")

    # The conversation so far. It grows every iteration; the LLM is stateless, so
    # the WHOLE list is re-sent on each call; that list is the agent's memory.
    messages = [
        SystemMessage(
            # Strict rules, because small models love to skip tools and do the math
            # themselves (often wrongly). Adjacent strings are joined into one.
            content=(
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
            )
        ),
        HumanMessage(content=question),  # the user's question
    ]

    for iteration in range(1, MAX_ITERATIONS + 1): # start of the ReAct loop (iteration = 1..10)
        print(f"\n--- Iteration {iteration} ---")

        # REASON: one LLM call. Returns an AIMessage that has EITHER text (.content)
        # OR a request to run tools (.tool_calls), depending on what the model decided.
        ai_message = llm_with_tools.invoke(messages) # This is the thought process of the agent, it may call tools and return a response
        
        # List of tool calls the agent wants to make (empty list if none). Each is a dict:
        #   {"name": "get_product_price", "args": {"product": "laptop"}, "id": "call_abc"}
        # ("toll" is a typo for "tool" in the variable names; it works the same.)
        toll_calls = ai_message.tool_calls # This is a list of tool calls the agent wants to make, if any

        # if no tool calls were made, the agent is done and we can return the final answer
        if not toll_calls:
            print("Agent has finished processing the question.")
            print(f"Final Answer: {ai_message.content}")
            return ai_message.content  # exit the loop and the function

        # Process only the FIRST tool call - force one tool call per iteration
        # (simpler to follow; a model may ask for several calls at once)
        tool_call = toll_calls[0]
        tool_name = tool_call.get("name")  # which tool, e.g. "get_product_price"
        tool_args = tool_call.get("args", {})  # its arguments as a dict, e.g. {"product": "laptop"}
        toll_call_id = tool_call.get("id")  # unique id: ties the result back to this request

        print(f"Tool Call: {tool_name} with args: {tool_args}")

        tool_to_use = tools_dict.get(tool_name)  # find the Tool by name (None if unknown)
        if tool_to_use is None:  # the model invented a tool that doesn't exist
            raise ValueError(f"Tool '{tool_name}' not found in tools_dict.")

        # ACT: run the real Python function. .invoke(dict) unpacks the dict into arguments.
        observation = tool_to_use.invoke(tool_args)  # Call the tool with the provided arguments

        print(f"    [Tool Results] Observation: {observation}")

        # OBSERVE: add both sides to the history so the next LLM call sees them:
        # the AI's tool request, then the tool's answer. The tool_call_id must match
        # the request's id, otherwise the model can't pair result with request.
        messages.append(ai_message)  # Add the AI's message to the conversation
        messages.append(
            ToolMessage(content=str(observation), tool_call_id=toll_call_id)  # content must be text
        )  # Add the tool's observation to the conversation

    # Only reached if the loop ran 10 times without a final answer
    print("Agent reached maximum iterations without providing a final answer.")
    return None


# ============================================================================
# MAIN: runs only when you execute this file directly
# ============================================================================
if __name__ == "__main__":
    print("Hello LangChain Agent (.bind_tools)!")
    print()
    # Expected flow: get_product_price("laptop") -> 1299.99,
    # then apply_discount(1299.99, "gold") -> 1000.99, then the final answer.
    result = run_agent("What is the price of a laptop with a gold discount?")
