from dotenv import load_dotenv
from pprint import pprint

load_dotenv()
from graph.chains.retrieval_grader import GradeDocuments, retrieval_grader
from graph.chains.generation import generation_chain
from graph.chains.hallucination_grader import (
    GradeHallucinations,
    hallucination_grader,
)
from ingestion import retriever
from graph.chains.router import question_router, RouteQuery

def test_retrieval_grader_answer_yes() -> None:
    question = "agent memory"
    docs = retriever.invoke(question)
    doc_txt = docs[0].page_content

    res: GradeDocuments = retrieval_grader.invoke(
        {"question": question, "document": doc_txt}
    )

    assert res.binary_score == "yes"

def test_retrieval_grader_answer_no() -> None:
    question = "agent memory"
    docs = retriever.invoke(question)
    doc_txt = docs[0].page_content

    res: GradeDocuments = retrieval_grader.invoke(
            {"question": "how to make pizza", "document": doc_txt}
        )
    assert res.binary_score == "no"


def test_generation_chain() -> None:
    question = "agent memory"
    docs = retriever.invoke(question)
    context = "\n\n".join(doc.page_content for doc in docs)
    generation = generation_chain.invoke({"context": context, "question": question})
    pprint(generation)

    assert generation.strip()


def test_hallucination_grader_answer_yes() -> None:
    question = "agent memory"
    docs = retriever.invoke(question)
    context = "\n\n".join(doc.page_content for doc in docs)

    generation = generation_chain.invoke({"context": context, "question": question})
    res: GradeHallucinations = hallucination_grader.invoke(
        {"documents": context, "generation": generation}
    )
    assert res.binary_score


def test_hallucination_grader_answer_no() -> None:
    question = "agent memory"
    docs = retriever.invoke(question)
    context = "\n\n".join(doc.page_content for doc in docs)

    res: GradeHallucinations = hallucination_grader.invoke(
        {
            "documents": context,
            "generation": "In order to make pizza we need to first start with the dough",
        }
    )
    assert not res.binary_score

def test_router_to_vectorstore() -> None:
    question = "agent memory"

    res: RouteQuery = question_router.invoke({"question": question})
    assert res.datasource == "vectorstore"


def test_router_to_websearch() -> None:
    question = "how to make pizza"

    res: RouteQuery = question_router.invoke({"question": question})
    assert res.datasource == "websearch"