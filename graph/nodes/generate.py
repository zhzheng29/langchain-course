from typing import Any, Dict

from graph.chains.generation import generation_chain
from graph.state import GraphState

def generate(state: GraphState) -> Dict[str, Any]:
    print("---GENERATE---")
    question = state["question"]
    documents = state["documents"]

    # Send only the text: the metadata is large and of no use to the model.
    context = "\n\n".join(doc.page_content for doc in documents)
    generation = generation_chain.invoke({"context": context, "question": question})
    return {
        "documents": documents,
        "question": question,
        "generation": generation,
        "attempts": state.get("attempts", 0) + 1,
    }

