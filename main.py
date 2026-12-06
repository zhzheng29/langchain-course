# ============================================================================
# hello-world: the smallest possible LangChain program
#
# One prompt template + one chat model, joined with `|` into a chain:
#   {"information": "..."} -> PromptTemplate -> LLM -> AIMessage -> print .content
# ============================================================================

# ============================================================================
# IMPORTS
# ============================================================================
from dotenv import load_dotenv  # reads the .env file into environment variables

# PromptTemplate: a plain-text prompt with {placeholders} filled in at run time
# (the chat version, ChatPromptTemplate, is used on the rag-gist branch)
from langchain_core.prompts import PromptTemplate

# ChatOpenAI: OpenAI chat model client (needs OPENAI_API_KEY)
from langchain_openai import ChatOpenAI

# ChatOllama: a model running locally through Ollama (free, no API key).
# Only used by the commented-out llm line below, so you can switch with one edit.
from langchain_ollama import ChatOllama

# Copy every KEY=value line in .env into os.environ.
# ChatOpenAI reads OPENAI_API_KEY from there; LangSmith tracing turns on here too
# if LANGSMITH_TRACING=true is in .env.
load_dotenv()


def main():  # all the work happens here; called at the bottom of the file
    print("Hello from langchain-course!")  # sanity check that the script started

    # The input text: a Wikipedia-style bio pasted in as a triple-quoted string.
    # Triple quotes let one string span many lines (newlines are kept).
    # This is the "information" the LLM will summarize.
    information = """
Elon Reeve Musk (/ˈiːlɒn/ ⓘ; born June 28, 1971) is an industrialist who is the chief executive officer (CEO) and largest shareholder of Tesla and SpaceX. He has been the wealthiest person in the world since 2025, becoming the only trillionaire in history (in terms of US dollars) in 2026; as of November 2026, Forbes estimates his net worth to be $849.7 billion.

Born into the wealthy Musk family in Pretoria, South Africa, Musk emigrated to Canada in 1989; he has Canadian citizenship as his mother was born there. He received bachelor's degrees in 1997 from the University of Pennsylvania before moving to California, United States, to pursue business ventures. In 1995, he co-founded Zip2, a web software company. Following its sale in 1999, he co-founded X.com, an e-commerce payment system that merged with Confinity in March 2000 to form PayPal. Musk also became an American citizen in 2002.

In 2002, Musk founded and became CEO and chief engineer of SpaceX, a space technology company. Musk joined Tesla as an angel investor in 2004 and became its CEO and product architect in 2008. In 2015, Musk co-founded OpenAI to advance artificial intelligence (AI) research, but later left; his growing discontent with the organization's direction and leadership in the 2020s AI boom led him to establish xAI, which became a subsidiary of SpaceX in 2026. In 2022, he acquired Twitter, a social networking service, and made significant changes, including rebranding it as X in 2023. His other businesses include Neuralink, a neurotechnology company that he co-founded in 2016, and the Boring Company, a tunneling company that he founded in 2017. In November 2025, Tesla approved a pay package worth $1 trillion for Musk, which he is to receive over 10 years if certain milestones are met, such as achieving a market capitalization of $8.5 trillion. Musk became the first US-dollar trillionaire upon the initial public offering of SpaceX in June 2026, though a SpaceX stock collapse brought him under the threshold by the next month.
"""


    # The prompt text. {information} is a placeholder: at run time it is replaced
    # by the bio above. Everything else is sent to the LLM word for word.
    summary_template = """
given the information {information} about a person I want you to create:
1. A short summary
2. two interesting facts about the person
"""

    # Turn the plain string into a PromptTemplate object (a Runnable, so it can go
    # in a chain with `|`).
    summary_prompt_template = PromptTemplate(
        input_variables=["information"],  # placeholder names the template expects
        template=summary_template,  # the text containing {information}
    )

    # The chat model. Creating it makes no API call; calls happen on .invoke().
    # temperature=0 -> pick the most likely words, so answers vary as little as possible.
    llm = ChatOpenAI(model="gpt-5", temperature=0)
    # Local alternative: comment the line above and uncomment this one to run a tiny
    # Gemma model on your own machine with Ollama (`ollama pull gemma3:270m` first).
    #llm = ChatOllama(model="gemma3:270m", temperature=0)

    # LCEL chain: `|` sends the output of the left step into the right step.
    #   PromptTemplate: dict -> prompt value (the filled-in text)
    #   llm:            prompt value -> AIMessage
    # Nothing runs yet; this only builds the pipeline.
    chain = summary_prompt_template | llm

    # RUN the chain. The dict key must match the {information} placeholder.
    # This is a real API call (costs tokens; shows up in LangSmith as one trace).
    response = chain.invoke({"information": information})

    # response is an AIMessage (text plus metadata like token usage).
    # .content is just the answer text. (No StrOutputParser in this chain.)
    print(response.content)


# ============================================================================
# MAIN: runs only when you execute `python main.py`,
# not when another file does `import main`
# ============================================================================
if __name__ == "__main__":
    main()  # start the program
