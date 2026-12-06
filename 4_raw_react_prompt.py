# ============================================================================
# Script 4 of 4: a ReAct agent with NO tool-calling API at all, just a prompt
#
# Scripts 1-3 relied on the model's built-in "function calling": the model
# returned structured tool calls. Here the model only produces TEXT. The prompt
# teaches it a format (Thought / Action / Action Input), and we use regular
# expressions to pull the tool name and arguments out of that text. This is how
# the original ReAct agents worked before models had native tool calling.
# ============================================================================

# ============================================================================
# IMPORTS / SETUP
# ============================================================================
# CHANGE 1: Add re + inspect — we'll parse tool calls from raw text instead of structured JSON.
import re  # regular expressions: find "Action: ..." etc. in the model's text
import inspect  # look at a function's signature/docstring to describe it in the prompt
from dotenv import load_dotenv  # reads the .env file into environment variables

load_dotenv()  # Load .env (LangSmith keys turn on tracing)

import ollama  # official Ollama Python client: talks to the local Ollama server
from langsmith import traceable  # records function calls as LangSmith traces

MAX_ITERATIONS = 10  # safety limit on LLM calls
MODEL = "qwen3.5:2b"  # local model name as Ollama knows it


# --- Tools (plain functions, traced with @traceable; no LangChain @tool) ---


@traceable(run_type="tool")  # shows each call in LangSmith as a "tool" run
def get_product_price(product: str) -> float:
    """Look up the price of a product in the catalog."""
    print(f"    >> Executing get_product_price(product='{product}')")  # shows when the tool really runs
    prices = {"laptop": 1299.99, "headphones": 149.95, "keyboard": 89.50}  # fake product catalog
    return prices.get(product, 0)  # 0 if the product isn't in the catalog


@traceable(run_type="tool")
def apply_discount(price: float, discount_tier: str) -> float:
    """Apply a discount tier to a price and return the final price.
    Available tiers: bronze, silver, gold."""
    print(f"    >> Executing apply_discount(price={price}, discount_tier='{discount_tier}')")
    # Arguments parsed from text are always STRINGS ("1299.99"), whatever the type
    # hint says, so convert to a number before doing math with it.
    price = float(price)
    discount_percentages = {"bronze": 5, "silver": 12, "gold": 23}  # tier -> % off
    discount = discount_percentages.get(discount_tier, 0)  # 0% if the tier is unknown
    return round(price * (1 - discount / 100), 2)  # e.g. 1299.99 gold -> 1000.99

# Name -> function lookup table. The names are what the model must write after "Action:".
tools = {
    "get_product_price": get_product_price,
    "apply_discount": apply_discount,
}

# CHANGE 3: Delete the JSON schemas. Tools now live inside the prompt as plain text.
# We derive descriptions from the functions themselves using inspect.

def get_tool_descriptions(tools_dict):  # {name: function} in -> one str, one line per tool
    descriptions = []
    for tool_name, tool_function in tools_dict.items():
        # __wrapped__ bypasses decorator wrappers (e.g., @traceable adds *, config=None)
        original_function = getattr(tool_function, "__wrapped__", tool_function)
        # e.g. "(product: str) -> float"
        signature = inspect.signature(original_function)
        # The docstring with its indentation cleaned up ("" if there is none)
        docstring = inspect.getdoc(tool_function) or ""
        # e.g. "get_product_price(product: str) -> float - Look up the price of a product in the catalog."
        descriptions.append(f"{tool_name}{signature} - {docstring}")
    return "\n".join(descriptions)

tool_descriptions = get_tool_descriptions(tools)  # pasted into the prompt below
tool_names = ", ".join(tools.keys())  # "get_product_price, apply_discount"

# The classic ReAct prompt. It's an f-string, so {tool_descriptions} and {tool_names}
# are filled in RIGHT NOW. {{question}} has doubled braces so it survives as the
# literal text "{question}", which is filled in later by react_prompt.format(...).
# The prompt ends with "Thought:" so the model's first words are its reasoning.
react_prompt = f"""
STRICT RULES — you must follow these exactly:
1. NEVER guess or assume any product price. You MUST call get_product_price first to get the real price.
2. Only call apply_discount AFTER you have received a price from get_product_price. Pass the exact price returned by get_product_price — do NOT pass a made-up number.
3. NEVER calculate discounts yourself using math. Always use the apply_discount tool.
4. If the user does not specify a discount tier, ask them which tier to use — do NOT assume one.

Answer the following questions as best you can. You have access to the following tools:

{tool_descriptions}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action, as comma separated values
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {{question}}
Thought:"""




# CHANGE 4: Drop tools= from ollama.chat(). The LLM has no idea it's an agent —
# all agency comes from the prompt above and our regex parsing below.

@traceable(name="Ollama Chat", run_type="llm")  # each LLM call shows up in LangSmith
def ollama_chat_traced(model, messages, options):
    # options: model settings such as temperature and stop sequences
    return ollama.chat(model=model, messages=messages, options=options)





# --- Agent Loop ---


@traceable(name="Ollama Agent Loop")  # groups the whole run under one parent trace
def run_agent(question: str):  # question str in -> final answer str out (or None)
    print(f"Question: {question}")
    print("=" * 60)  # divider line of 60 "=" characters


    # CHANGE 5: One prompt string replaces the system/user message split.
    prompt = react_prompt.format(question=question)  # fill in {question}
    # The scratchpad holds the agent's work so far (Thought/Action/Observation lines).
    # It starts empty and grows every iteration.
    scratchpad = "" 

    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"\n--- Iteration {iteration} ---")
        # The model has no memory between calls, so each call gets the prompt plus
        # everything that happened so far.
        full_prompt = prompt + scratchpad

        # Stop token prevents the LLM from generating its own Observation —
        # we inject the real tool result instead.
        response = ollama_chat_traced(
            model=MODEL,
            messages=[{"role": "user", "content": full_prompt}],  # a single user message
            options={"stop": ["\nObservation"], "temperature": 0},  # stop sequence + least random
        )
        output = response.message.content  # the model's raw text
        # Ollama ignores the stop option for qwen3.5 models, so the LLM keeps going
        # and hallucinates its own Observation + Final Answer. Enforce the stop
        # client-side: drop everything from the first "Observation" onward.
        # re.split(..., maxsplit=1)[0] = the text BEFORE the first match.
        output = re.split(r"\n\s*Observation", output, maxsplit=1)[0].rstrip()
        print(f"LLM Output:\n{output}")

        # Check for a final answer first: if the model wrote "Final Answer: ...", we're done.
        print(f"  [Parsing] Looking for Final Answer in LLM output...")
        # (.+) captures the rest of that line (. doesn't match a newline)
        final_answer_match = re.search(r"Final Answer:\s*(.+)", output)
        if final_answer_match:  # None if the pattern wasn't found
            final_answer = final_answer_match.group(1).strip()  # group(1) = the captured text
            print(f"  [Parsed] Final Answer: {final_answer}")
            print("\n" + "=" * 60)
            print(f"Final Answer: {final_answer}")
            return final_answer



        # CHANGE 6: Parse tool calls from raw text with regex — fragile if LLM doesn't follow format.
        print(f"  [Parsing] Looking for Action and Action Input in LLM output...")

        # e.g. "Action: get_product_price"  -> group(1) = "get_product_price"
        action_match = re.search(r"Action:\s*(.+)", output)
        # e.g. "Action Input: laptop"       -> group(1) = "laptop"
        action_input_match = re.search(r"Action Input:\s*(.+)", output)

        # The model didn't follow the format: nothing we can run, so give up
        if not action_match or not action_input_match:
            print(
                "  [Parsing] ERROR: Could not parse Action/Action Input from LLM output"
            )
            break  # leave the loop -> falls through to "Max iterations" below

        tool_name = action_match.group(1).strip()
        tool_input_raw = action_input_match.group(1).strip()

        print(f"  [Tool Selected] {tool_name} with args: {tool_input_raw}")

        # Split comma-separated args; strip key= prefix if LLM outputs key=value format
        #   "1299.99, gold"                     -> ["1299.99", "gold"]
        #   "price=1299.99, discount_tier='gold'" -> ["1299.99", "gold"]  (quotes stripped too)
        raw_args = [x.strip() for x in tool_input_raw.split(",")]
        args = [x.split("=", 1)[-1].strip().strip("'\"") for x in raw_args]

        print(f"  [Tool Executing] {tool_name}({args})...")
        if tool_name not in tools:
            # Unlike scripts 1-3 we don't crash: the error goes back to the model as the
            # Observation, so it can correct itself on the next iteration.
            observation = f"Error: Tool '{tool_name}' not found. Available tools: {list(tools.keys())}"
        else:
            # *args passes the list items as POSITIONAL arguments (in order), all strings
            observation = str(tools[tool_name](*args))


        print(f"  [Tool Result] {observation}")

        # CHANGE 7: History is one growing string re-sent every iteration (replaces messages.append).
        # Append what the model wrote, the REAL observation, and a fresh "Thought:"
        # so the model continues reasoning from there on the next call.
        scratchpad += f"{output}\nObservation: {observation}\nThought:"


    # Reached after MAX_ITERATIONS, or after the `break` on a parse error
    print("ERROR: Max iterations reached without a final answer")
    return None


# ============================================================================
# MAIN: runs only when you execute this file directly
# ============================================================================
if __name__ == "__main__":
    print("Hello LangChain Agent (.bind_tools)!")  # (title copied from script 1)
    print()
    result = run_agent("What is the price of a laptop after applying a gold discount?")
