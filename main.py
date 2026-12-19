"""
main.py — the entry point that will build and run the REFLEXION agent.

BIG PICTURE
-----------
A Reflexion agent improves its own answer in a loop instead of answering once:

        START
          |
          v
    +-----------+
    | draft     |   write a first answer + critique it (what's missing/extra)
    +-----------+   + suggest search queries to fill the gaps
          |
          v
    +-----------+
    | execute   |   run those search queries (tools)
    | tools     |
    +-----------+
          |
          v
    +-----------+   not done yet
    | revise    | ----------------> back to "execute tools"
    +-----------+
          |  max iterations reached
          v
         END

Right now this file is just a starting stub. As the project grows, the graph
will be built here (like main.py on the ReAct branch), using the chains
from chains.py and the data shapes from schemas.py.
"""

# load_dotenv: reads the ".env" file and loads its key=value pairs
# (e.g. OPENAI_API_KEY, TAVILY_API_KEY) into environment variables, so the
# LLM and search tool can find your API keys automatically.
from dotenv import load_dotenv

# Actually load the variables from the .env file.
load_dotenv()


# This block runs only when you execute this file directly
# (e.g. `python main.py`), not when another file imports it.
if __name__ == "__main__":
    print("Hello from Reflexion Agent")
