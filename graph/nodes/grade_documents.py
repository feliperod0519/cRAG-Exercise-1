from typing import Any,Dict

from graph.chains.retrieval_grader import retrieval_grader
from graph.state import GraphState

def grade_documents(state:GraphState)->Dict[str,Any]:
    """
    Determines if the retreived docs are relevant to the question
    If any doc is not relevant, a flag will be set to run a web search
    input: current graph state
    returns: dict with filtered out docs (non-relevant)
    """
    print("---> CHECK DOC RELEVANCE TO QUESTION <---")
    question = state.get("question")
    documents = state.get("documents")
    web_search = False
    filtered_docs = []
    #filtered_docs = [d for score in [retrieval_grader.invoke({"question":question,"document":d.page_content}) for d in documents] if score.lower()=="yes"]
    for d in documents:
        score = retrieval_grader.invoke(
            { 
             "question": question, 
             "document": d.page_content
            }
        )
        grade = score.binary_score
        if grade.lower() == "yes":
            print("-- GRADE: RELEVANT DOCUMENT --")
            filtered_docs.append(d)
        else:
            print("-- GRADE: NON-RELEVANT DOCUMENT --")
            web_search = True
            continue
    return { 
            "documents":filtered_docs,
            "question": question,
            "web_search": web_search
           }