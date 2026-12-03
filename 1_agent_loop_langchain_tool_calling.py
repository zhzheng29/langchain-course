from dotenv import load_dotenv
from langsmith.types import Agent
load_dotenv()  # Load environment variables from .env file

from langchain.chat_models import init_chat_model
from langchain.tools import tool # turn python functions into tools agent can call
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langsmith import traceable

MAX_ITERATIONS = 10
MODEL = "qwen3.5:2b"

# --- Tools (LanChain @tool decorator) ---
@tool
def get_product_price(product: str) -> float:
    """
    Get the price of a product.
    """
    print(f"    >>Excuting get_product_price(product='{product}'")
    prices = {"laptop": 1299.99, "headphones": 149.95, "keyboard": 89.50}
    return prices.get(product, 0)  # Return 0 if product not found

@tool
def apply_discount(price: float, discount_tier: str) -> float:
    """
    Apply a discount to a price and return the discounted price.
    Avialable tiers: bronze: 5%, silver: 12%, gold: 23%
    """
    print(f"    >>Excuting apply_discount(price={price}, discount_tier={discount_tier})")
    discount_percentages = {"bronze": 5, "silver": 12, "gold": 23}
    discount = discount_percentages.get(discount_tier, 0)  # Default to 0% if tier not found

    return round(price * (1 - discount / 100),2)  # Return discounted price rounded to 2 decimal places

# --- Agent Loop ---
@traceable(name="Agent Loop with LangChain Tool Calling")
def run_agent(question: str):
    tools = [get_product_price, apply_discount]
    tools_dict = {t.name: t for t in tools}

    llm = init_chat_model(model=f"ollama:{MODEL}", temperature=0)
    llm_with_tools = llm.bind_tools(tools)

    print(f"Question: {question}")
    print("*** Agent is thinking... ***")

    messages = [
        SystemMessage(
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
        HumanMessage(content=question),
    ]

    for iteration in range(1, MAX_ITERATIONS + 1): # start of the ReAct loop
        print(f"\n--- Iteration {iteration} ---")

        ai_message = llm_with_tools.invoke(messages) # This is the thought process of the agent, it may call tools and return a response
        
        toll_calls = ai_message.tool_calls # This is a list of tool calls the agent wants to make, if any

        # if no tool calls were made, the agent is done and we can return the final answer
        if not toll_calls:
            print("Agent has finished processing the question.")
            print(f"Final Answer: {ai_message.content}")
            return ai_message.content

        # Process only the FIRST tool call - force one tool call per iteration
        tool_call = toll_calls[0]
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args", {})
        toll_call_id = tool_call.get("id")

        print(f"Tool Call: {tool_name} with args: {tool_args}")

        tool_to_use = tools_dict.get(tool_name)
        if tool_to_use is None:
            raise ValueError(f"Tool '{tool_name}' not found in tools_dict.")

        observation = tool_to_use.invoke(tool_args)  # Call the tool with the provided arguments

        print(f"    [Tool Results] Observation: {observation}")

        messages.append(ai_message)  # Add the AI's message to the conversation
        messages.append(
            ToolMessage(content=str(observation), tool_call_id=toll_call_id)
        )  # Add the tool's observation to the conversation

    print("Agent reached maximum iterations without providing a final answer.")
    return None






    

if __name__ == "__main__":
    print("Hello LangChain Agent (.bind_tools)!")
    print()
    result = run_agent("What is the price of a laptop with a gold discount?")
