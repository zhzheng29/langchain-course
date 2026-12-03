from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langsmith.types import Agent
load_dotenv()  # Load environment variables from .env file

## not using LangChain at all, just using the raw function calling interface
#from langchain.chat_models import init_chat_model
#from langchain.tools import tool # turn python functions into tools agent can call
#from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langsmith import traceable

# Use Ollama SDK directly for raw function calling
import ollama

MAX_ITERATIONS = 10
MODEL = "qwen3.5:2b"

# --- Tools () ---
#@tool # Not using LangChain @tool decorator, just using raw function calling
# The two functions below will be called directly by the agent using the raw function calling interface, not through LangChain's tool system.

@traceable(run_type="tool", name="get_product_price")
def get_product_price(product: str) -> float:
    """
    Get the price of a product.
    """
    print(f"    >>Excuting get_product_price(product='{product}'")
    prices = {"laptop": 1299.99, "headphones": 149.95, "keyboard": 89.50}
    return prices.get(product, 0)  # Return 0 if product not found

#@tool # Not using LangChain @tool decorator, just using raw function calling
@traceable(run_type="tool", name="apply_discount")
def apply_discount(price: float, discount_tier: str) -> float:
    """
    Apply a discount to a price and return the discounted price.
    Avialable tiers: bronze: 5%, silver: 12%, gold: 23%
    """
    print(f"    >>Excuting apply_discount(price={price}, discount_tier={discount_tier})")
    discount_percentages = {"bronze": 5, "silver": 12, "gold": 23}
    discount = discount_percentages.get(discount_tier, 0)  # Default to 0% if tier not found

    return round(price * (1 - discount / 100),2)  # Return discounted price rounded to 2 decimal places

# difference: without @tool, we must MANUALLY define the JSONschema for each function
# This is exactly what LangChain's @tool decorator generates automatically
# from the function's type hints and docstring.

tools_for_llm = [
    {
        "type": "function",
        "function": {
            "name": "get_product_price",
            "description": "Look up the price of a product in the catalog.",
            "parameters": {
                "type": "object",
                "properties": {
                    "product": {
                        "type": "string",
                        "description": "The product name, e.g. 'laptop', 'headphones', 'keyboard'",
                    },
                },
                "required": ["product"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "apply_discount",
            "description": "Apply a discount tier to a price and return the final price. Available tiers: bronze, silver, gold.",
            "parameters": {
                "type": "object",
                "properties": {
                    "price": {"type": "number", "description": "The original price"},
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

# --- Helper: traced Ollama call ---
@traceable(run_type="llm", name="Ollama LLM Call")
def ollama_chat_traced(messages):

    response = ollama.chat(
        model=MODEL,
        messages=messages,
        tools=tools_for_llm,  # Pass the tools to the LLM for function calling
    )
    return response



# --- Agent Loop ---
@traceable(name="Ollama Agent Loop with raw function tool Calling")
def run_agent(question: str):
    tools = [get_product_price, apply_discount]
    #tools_dict = {t.name: t for t in tools} # not using LangChain @tool decorator, so we don't have t.name
    tools_dict = {
        "get_product_price": get_product_price,
        "apply_discount": apply_discount,
    }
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
    messages = [
        {
            "role": "system",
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
        {"role": "user", "content": question},
    ]


    for iteration in range(1, MAX_ITERATIONS + 1): # start of the ReAct loop
        print(f"\n--- Iteration {iteration} ---")

        # ai_message = llm_with_tools.invoke(messages) # This is the thought process of the agent, it may call tools and return a response
        
        # tool_calls = ai_message.tool_calls # This is a list of tool calls the agent wants to make, if any

        # Difference 5: ollama.chat() directly, instead of using LangChain's llm_with_tools.invoke()
        response = ollama_chat_traced(messages)
        ai_message = response.message

        tool_calls = ai_message.tool_calls  # This is a list of tool calls the agent wants to make, if any
        
          # The AI's message is the response from ollama.chat()
        # if no tool calls were made, the agent is done and we can return the final answer
        if not tool_calls:
            print("Agent has finished processing the question.")
            print(f"Final Answer: {ai_message.content}")
            return ai_message.content

        # Process only the FIRST tool call - force one tool call per iteration

        tool_call = tool_calls[0]
        # Difference 6: Attribute access (.function.name) instead of dic access (.get("name"))
        
        # tool_name = tool_call.get("name")
        # tool_args = tool_call.get("args", {})
        # tool_call_id = tool_call.get("id")
        tool_name = tool_call.function.name
        tool_args = tool_call.function.arguments


        print(f"Tool Call: {tool_name} with args: {tool_args}")

        tool_to_use = tools_dict.get(tool_name)
        if tool_to_use is None:
            raise ValueError(f"Tool '{tool_name}' not found in tools_dict.")
        # Difference 7: Direct function call instead of tool.invoke() method, since we are not using LangChain's @tool decorator
        
        #observation = tool_to_use.invoke(tool_args)  # Call the tool with the provided arguments
        observation = tool_to_use(**tool_args)  # Call the tool with the provided arguments

       # print(f"    [Tool Results] Observation: {observation}")
        print(f"  [Tool Result] {observation}")

        messages.append(ai_message)  # Add the AI's message to the conversation
        # messages.append(
        #     ToolMessage(content=str(observation), tool_call_id=toll_call_id)
        # )  # Add the tool's observation to the conversation

        # Difference 8: Append the tool's observation in the raw Ollama format, not LangChain's ToolMessage class
        messages.append(
            {
                "role": "tool",
                "content": str(observation),
            }
        )  # Add the tool's observation to the conversation

    print("Agent reached maximum iterations without providing a final answer.")
    return None


if __name__ == "__main__":
    print("Hello LangChain Agent (.bind_tools)!")
    print()
    result = run_agent("What is the price of a laptop with a gold discount?")
