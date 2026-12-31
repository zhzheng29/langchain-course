"""Draws graph.png, including the router and graders.

LangGraph only draws nodes, and these are chains called from inside nodes and
conditional edges. This diagram is written by hand to show them, so update
it whenever the workflow in graph.py changes.
"""

from langchain_core.runnables.graph_mermaid import draw_mermaid_png

DIAGRAM = """
flowchart TD
    start([start]) --> question_router{{question_router}}
    question_router -. vectorstore .-> retrieve
    question_router -. websearch .-> websearch
    retrieve --> grade_documents["grade_documents<br/>(uses retrieval_grader)"]
    grade_documents -. all relevant .-> generate
    grade_documents -. any not relevant .-> websearch
    websearch --> generate
    generate --> hallucination_grader{{hallucination_grader}}
    hallucination_grader -. not supported .-> generate
    hallucination_grader -. grounded .-> answer_grader{{answer_grader}}
    hallucination_grader -. give up .-> finish([end])
    answer_grader -. not useful .-> websearch
    answer_grader -. useful / give up .-> finish

    classDef node fill:#f2f0ff,stroke:#7c6bd6,color:#222
    classDef grader fill:#fff3d6,stroke:#d69a1e,color:#222
    classDef terminal fill:#dff5e3,stroke:#3c9a55,color:#222
    class retrieve,generate,websearch node
    class question_router,grade_documents,hallucination_grader,answer_grader grader
    class start,finish terminal
"""


def draw(path: str = "graph.png") -> None:
    """Render the diagram with the mermaid.ink web service."""
    draw_mermaid_png(DIAGRAM, output_file_path=path)


if __name__ == "__main__":
    draw()
