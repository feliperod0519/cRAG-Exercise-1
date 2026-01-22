from dotenv import load_dotenv

from langgraph.graph import END, StateGraph

from graph.chains.answer_grader import answer_grader
from graph.chains.hallucination_grader import hallucination_grader

from graph.consts import RETRIEVE, GRADE_DOCUMENTS, GENERATE, WEBSEARCH
from graph.nodes import generate, grade_documents, retrieve, web_search
from graph.state import GraphState
from graph.chains.router import RouteQuery, question_router

load_dotenv()

def decide_to_generate(state):
    print("---> CHECK OR ASSESS DOCUMENTS TO GRADE <---")
    if state["web_search"]:
        print("---> Not all documents are relevant to question <---")
        return WEBSEARCH
    else:
        print("--> Go to Generate <--")
        return GENERATE
    
def grade_generation_grounded_in_documents_and_question(state: GraphState) -> str:
    print("---CHECK HALLUCINATIONS---")
    question = state["question"]
    documents = state["documents"]
    generation = state["generation"]

    score = hallucination_grader.invoke(
        {"documents": documents, "generation": generation}
    )

    if hallucination_grade := score.binary_score:
        print("---DECISION: GENERATION IS GROUNDED IN DOCUMENTS---")
        print("---GRADE GENERATION vs QUESTION---")
        score = answer_grader.invoke({"question": question, "generation": generation})
        if answer_grade := score.binary_score:
            print("---DECISION: GENERATION ADDRESSES QUESTION---")
            return "useful"
        else:
            print("---DECISION: GENERATION DOES NOT ADDRESS QUESTION---")
            return "not useful"
    else:
        print("---DECISION: GENERATION IS NOT GROUNDED IN DOCUMENTS, RE-TRY---")
        return "not supported"
    
def route_question(state:GraphState) -> str:
    print("--- ROUTE QUESTION ---")
    question = state.get("question")
    source:RouteQuery = question_router.invoke({"question":question})
    if source.datasource == WEBSEARCH:
        print("-- ROUTE QUESTION TO WEB SEARCH --")
        return WEBSEARCH
    elif source.datasource == "vectorstore":
        print("-- ROUTE QUESTION TO RAG --")
        return RETRIEVE

wf = StateGraph(GraphState)
wf.add_node(RETRIEVE,retrieve)
wf.add_node(GRADE_DOCUMENTS,grade_documents)
wf.add_node(WEBSEARCH,web_search)
wf.add_node(GENERATE,generate)

wf.set_conditional_entry_point(route_question, path_map={
                                                            WEBSEARCH: WEBSEARCH,
                                                            RETRIEVE: RETRIEVE
                                                        })

wf.set_entry_point(RETRIEVE)
wf.add_edge(RETRIEVE,GRADE_DOCUMENTS)
wf.add_conditional_edges(
    GRADE_DOCUMENTS,
    decide_to_generate,
    path_map={ WEBSEARCH: WEBSEARCH,GENERATE:GENERATE }
)
wf.add_conditional_edges(
    GENERATE,
    grade_generation_grounded_in_documents_and_question,
    path_map={
        "not supported": GENERATE,
        "useful": END,
        "not useful":WEBSEARCH
    }
)
wf.add_edge(WEBSEARCH,GENERATE)
wf.add_edge(GENERATE,END)

app = wf.compile()
app.get_graph().draw_mermaid_png(output_file_path='graph-mermaid.png')