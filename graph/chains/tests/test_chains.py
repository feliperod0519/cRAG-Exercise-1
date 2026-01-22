from dotenv import load_dotenv

load_dotenv()

from graph.chains.retrieval_grader import GradeDocuments, retrieval_grader
from ingestion import retriever
from graph.chains.generation import generation_chain

from graph.chains.hallucination_grader import hallucination_grader, GradeHallucinations

from graph.chains.router import question_router, RouteQuery

from pprint import pprint

def test_retrieval_grader_answer_yes()->None:
    docs = retriever.invoke("agent memory")
    doc = docs[0].page_content
    res: GradeDocuments = retrieval_grader.invoke(
        {"question":"agent memory","document":doc}
    )
    assert res.binary_score == "yes"

def test_retrieval_grader_answer_no()->None:
    docs = retriever.invoke("agent memory")
    doc = docs[0].page_content
    res: GradeDocuments = retrieval_grader.invoke(
        {"question":"how to make pizza","document":doc}
    )
    assert res.binary_score == "no"

def test_generation_chain()->None:
    question = "agent memory"
    docs = retriever.invoke(question)
    generation = generation_chain.invoke({"context":docs,"question":question})
    pprint(generation)

def test_hallucination_grader_answer_yes() -> None:
    question = "agent memory"
    docs = retriever.invoke(question)

    generation = generation_chain.invoke({"context": docs, "question": question})
    res: GradeHallucinations = hallucination_grader.invoke(
        {"documents": docs, "generation": generation}
    )
    assert res.binary_score


def test_hallucination_grader_answer_no() -> None:
    question = "agent memory"
    docs = retriever.invoke(question)

    res: GradeHallucinations = hallucination_grader.invoke(
        {
            "documents": docs,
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

def test_foo()->None:
    assert 1==1