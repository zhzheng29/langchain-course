# ============================================================================
# Script 2 of 4: the same agent loop with NO LangChain, just the raw Ollama SDK
#
# Same tools, same rules, same question as script 1. Everything LangChain did
# for us (tool schemas, message classes, .invoke) is now done by hand, so you
# can see what it was hiding. The old LangChain lines are left in as comments
# next to their replacements; look for "Difference N".
# ============================================================================

# ============================================================================
# IMPORTS / SETUP
# ============================================================================
from dotenv import load_dotenv  # reads the .env file into environment variables
from langchain.chat_models import init_chat_model  # (unused: leftover from script 1)
from langsmith.types import Agent  # (unused in this script)
load_dotenv()  # Load environment variables from .env file (LangSmith keys turn on tracing)

## not using LangChain at all, just using the raw function calling interface
# Difference 1: the LangChain imports from script 1 are gone:
#from langchain.chat_models import init_chat_model
#from langchain.tools import tool # turn python functions into tools agent can call
#from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
# LangSmith tracing still works without LangChain, but now we add it by hand with @traceable
from langsmith import traceable

# Use Ollama SDK directly for raw function calling
import ollama  # official Ollama Python client: talks to the local Ollama server

MAX_ITERATIONS = 10  # safety limit on LLM calls
MODEL = "qwen3.5:2b"  # local model name as Ollama knows it (no "ollama:" prefix here)

# --- Tools (plain Python functions) ---
#@tool # Not using LangChain @tool decorator, just using raw function calling
# The two functions below will be called directly by the agent using the raw function calling interface, not through LangChain's tool system.
# Difference 2: @traceable(run_type="tool") replaces @tool. It doesn't describe the tool
# to the LLM at all; it only makes each call show up in LangSmith as a "tool" run
# (LangChain's @tool did that tracing for free).

@traceable(run_type="tool", name="get_product_price")
def get_product_price(product: str) -> float:
    """
    Get the price of a product.
    """
    print(f"    >>Excuting get_product_price(product='{product}'")  # shows when the tool really runs
    prices = {"laptop": 1299.99, "headphones": 149.95, "keyboard": 89.50}  # fake product catalog
    return prices.get(product, 0)  # Return 0 if product not found

#@tool # Not using LangChain @tool decorator, just using raw function calling
@traceable(run_type="tool", name="apply_discount")
def apply_discount(price: float, discount_tier: str) -> float:
    """
    Apply a discount to a price and return the discounted price.
    Avialable tiers: bronze: 5%, silver: 12%, gold: 23%
    """
    print(f"    >>Excuting apply_discount(price={price}, discount_tier={discount_tier})")
    discount_percentages = {"bronze": 5, "silver": 12, "gold": 23}  # tier -> % off
    discount = discount_percentages.get(discount_tier, 0)  # Default to 0% if tier not found

    return round(price * (1 - discount / 100),2)  # Return discounted price rounded to 2 decimal places

# Difference 3: without @tool, we must MANUALLY define the JSON schema for each function
# This is exactly what LangChain's @tool decorator generates automatically
# from the function's type hints and docstring.
# It's the standard "function calling" format (the same shape OpenAI uses). The LLM
# never sees your Python code, only these descriptions. So "name" must match the
# keys in tools_dict, and the descriptions are what the model uses to choose a tool.

tools_for_llm = [
    {  # tool #1
        "type": "function",  # the only tool type: "a function you can call"
        "function": {
            "name": "get_product_price",  # the name the model will put in its tool call
            "description": "Look up the price of a product in the catalog.",  # when to use it
            "parameters": {  # a JSON Schema describing the arguments
                "type": "object",  # the arguments arrive as one object/dict...
                "properties": {  # ...with these keys:
                    "product": {
                        "type": "string",  # Python str -> JSON "string"
                        "description": "The product name, e.g. 'laptop', 'headphones', 'keyboard'",
                    },
                },
                "required": ["product"],  # the model must always fill these in
            },
        },
    },
    {  # tool #2
        "type": "function",
        "function": {
            "name": "apply_discount",
            "description": "Apply a discount tier to a price and return the final price. Available tiers: bronze, silver, gold.",
            "parameters": {
                "type": "object",
                "properties": {
                    "price": {"type": "number", "description": "The original price"},  # float -> "number"
                    "discount_tier": {
                        "type": "string",
                        "description": "The discount tier: 'bronze', 'silver', or 'gold'",
                    },
                },
                "required": ["price", "discount_tier"],
            },
        },
    },
]

# NOTE: Ollama can also auto-generate these schemas if you pass the functions
# directly as tools (similar to LangChain's @tool decorator):
#   tools_for_llm = [get_product_price, apply_discount]
# However, this requires your docstrings to follow the Google docstring format
# so Ollama can parse parameter descriptions from the Args section. For example:
#   def get_product_price(product: str) -> float:
#       """Look up the price of a product in the catalog.
#
#       Args:
#           product: The product name, e.g. 'laptop', 'headphones', 'keyboard'.
#
#       Returns:
#           The price of the product, or 0 if not found.
#       """
# We keep the manual JSON version here so you can see what @tool hides from you.
# (Script 3 does exactly this auto-generation.)

# --- Helper: traced Ollama call ---
# ollama.chat() isn't traced automatically (LangChain models were), so we wrap it
# in a function marked run_type="llm" to make each call show up in LangSmith.
@traceable(run_type="llm", name="Ollama LLM Call")
def ollama_chat_traced(messages):  # list of message dicts in -> Ollama ChatResponse out

    response = ollama.chat(
        model=MODEL,  # which local model
        messages=messages,  # the whole conversation so far
        tools=tools_for_llm,  # Pass the tools to the LLM for function calling (= script 1's bind_tools)
    )
    return response  # response.message is the model's reply



# --- Agent Loop ---
# Groups every LLM and tool call below under one parent trace in LangSmith
@traceable(name="Ollama Agent Loop with raw function tool Calling")
def run_agent(question: str):  # question str in -> final answer str out (or None)
    tools = [get_product_price, apply_discount]  # (not used below; kept from script 1)
    #tools_dict = {t.name: t for t in tools} # not using LangChain @tool decorator, so we don't have t.name
    # Difference 4: the name -> function lookup table is typed out by hand.
    # The keys must match the "name" fields in tools_for_llm exactly.
    tools_dict = {
        "get_product_price": get_product_price,
        "apply_discount": apply_discount,
    }
    # No model object and no bind_tools: the tools are passed on every ollama.chat() call instead
    #llm = init_chat_model(model=f"ollama:{MODEL}", temperature=0)
    #llm_with_tools = llm.bind_tools(tools)

    print(f"Question: {question}")
    print("*** Agent is thinking... ***")

    # messages = [
    #     SystemMessage(
    #         content=(
    #             "You are a helpful shopping assistant. "
    #             "You have access to a product catalog tool "
    #             "and a discount tool.\n\n"
    #             "STRICT RULES — you must follow these exactly:\n"
    #             "1. NEVER guess or assume any product price. "
    #             "You MUST call get_product_price first to get the real price.\n"
    #             "2. Only call apply_discount AFTER you have received "
    #             "a price from get_product_price. Pass the exact price "
    #             "returned by get_product_price — do NOT pass a made-up number.\n"
    #             "3. NEVER calculate discounts yourself using math. "
    #             "Always use the apply_discount tool.\n"
    #             "4. If the user does not specify a discount tier, "
    #             "ask them which tier to use — do NOT assume one."
    #         )
    #     ),
    #     HumanMessage(content=question),
    # ]

    # the messages are now in the raw Ollama format, not LangChain's SystemMessage/HumanMessage/ToolMessage classes
    # Each message is a plain dict {"role": ..., "content": ...}. This is all that
    # SystemMessage / HumanMessage turn into before being sent to the model anyway.
    messages = [
        {
            "role": "system",  # = SystemMessage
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
        {"role": "user", "content": question},  # = HumanMessage
    ]


    for iteration in range(1, MAX_ITERATIONS + 1): # start of the ReAct loop
        print(f"\n--- Iteration {iteration} ---")

        # ai_message = llm_with_tools.invoke(messages) # This is the thought process of the agent, it may call tools and return a response
        
        # tool_calls = ai_message.tool_calls # This is a list of tool calls the agent wants to make, if any

        # Difference 5: ollama.chat() directly, instead of using LangChain's llm_with_tools.invoke()
        response = ollama_chat_traced(messages)
        ai_message = response.message  # Ollama Message object: .role, .content, .tool_calls

        # List of ToolCall objects, or None when the model answered in plain text
        tool_calls = ai_message.tool_calls  # This is a list of tool calls the agent wants to make, if any
        
          # The AI's message is the response from ollama.chat()
        # if no tool calls were made, the agent is done and we can return the final answer
        if not tool_calls:  # covers both None and an empty list
            print("Agent has finished processing the question.")
            print(f"Final Answer: {ai_message.content}")
            return ai_message.content

        # Process only the FIRST tool call - force one tool call per iteration

        tool_call = tool_calls[0]
        # Difference 6: Attribute access (.function.name) instead of dict access (.get("name"))
        # Ollama's shape: tool_call.function.name / tool_call.function.arguments.
        # There is no tool call id in Ollama's format, so none is saved.
        
        # tool_name = tool_call.get("name")
        # tool_args = tool_call.get("args", {})
        # tool_call_id = tool_call.get("id")
        tool_name = tool_call.function.name  # e.g. "get_product_price"
        tool_args = tool_call.function.arguments  # already a dict, e.g. {"product": "laptop"}


        print(f"Tool Call: {tool_name} with args: {tool_args}")

        tool_to_use = tools_dict.get(tool_name)  # find the function by name (None if unknown)
        if tool_to_use is None:  # the model invented a tool that doesn't exist
            raise ValueError(f"Tool '{tool_name}' not found in tools_dict.")
        # Difference 7: Direct function call instead of tool.invoke() method, since we are not using LangChain's @tool decorator
        # **tool_args unpacks the dict into keyword arguments:
        #   {"price": 1299.99, "discount_tier": "gold"} -> apply_discount(price=1299.99, discount_tier="gold")
        
        #observation = tool_to_use.invoke(tool_args)  # Call the tool with the provided arguments
        observation = tool_to_use(**tool_args)  # Call the tool with the provided arguments

       # print(f"    [Tool Results] Observation: {observation}")
        print(f"  [Tool Result] {observation}")

        # Ollama accepts its own Message object back in the list, next to the plain dicts
        messages.append(ai_message)  # Add the AI's message to the conversation
        # messages.append(
        #     ToolMessage(content=str(observation), tool_call_id=toll_call_id)
        # )  # Add the tool's observation to the conversation

        # Difference 8: Append the tool's observation in the raw Ollama format, not LangChain's ToolMessage class
        # role "tool" = ToolMessage. No tool_call_id: Ollama's format doesn't need one;
        # the result is read in order, right after the AI message that asked for it.
        messages.append(
            {
                "role": "tool",
                "content": str(observation),  # content must be text
            }
        )  # Add the tool's observation to the conversation

    # Only reached if the loop ran MAX_ITERATIONS times without a final answer
    print("Agent reached maximum iterations without providing a final answer.")
    return None


# ============================================================================
# MAIN: runs only when you execute this file directly
# ============================================================================
if __name__ == "__main__":
    print("Hello LangChain Agent (.bind_tools)!")  # (title copied from script 1)
    print()
    result = run_agent("What is the price of a laptop with a gold discount?")
