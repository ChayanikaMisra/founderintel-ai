from langgraph.graph import END, StateGraph

from packages.agents.company_analysis_node import company_analysis_node
from packages.agents.evaluation_node import evaluation_node
from packages.agents.investor_memo_node import investor_memo_node
from packages.agents.response_formatter_node import response_formatter_node
from packages.agents.risk_analysis_node import risk_analysis_node
from packages.agents.state import DeckAnalysisState
from packages.rag.rag_pipeline import build_deck_context
from packages.schemas.deck import DeckAnalyzeResponse


def _build_rag_context_node(state: DeckAnalysisState) -> dict:
    """
    Node 1 — runs the RAG pipeline from Step 5.
    Reads: state["deck_text"]
    Writes: state["rag_context"]

    Making RAG context-building a graph node (rather than running it before
    the graph) means it appears in the graph topology and is testable
    as a named step like any other node.
    """
    context = build_deck_context(state["deck_text"])
    return {"rag_context": context}


def _build_graph():
    """
    Assemble and compile the linear analysis graph.

    Graph topology:
      build_rag_context → company_analysis → risk_analysis → investor_memo → response_formatter → END

    Why linear for now?
    A linear graph is the simplest possible structure. It runs each node
    sequentially in a fixed order with no branching. This is the right
    starting point — we can add conditional routing, retries, and parallel
    branches in later steps once we understand what needs them.
    """
    graph = StateGraph(DeckAnalysisState)

    graph.add_node("build_rag_context", _build_rag_context_node)
    graph.add_node("company_analysis", company_analysis_node)
    graph.add_node("risk_analysis", risk_analysis_node)
    graph.add_node("investor_memo", investor_memo_node)
    graph.add_node("response_formatter", response_formatter_node)
    graph.add_node("evaluation", evaluation_node)

    # Linear edges: each node flows to the next
    graph.set_entry_point("build_rag_context")
    graph.add_edge("build_rag_context", "company_analysis")
    graph.add_edge("company_analysis", "risk_analysis")
    graph.add_edge("risk_analysis", "investor_memo")
    graph.add_edge("investor_memo", "response_formatter")
    graph.add_edge("response_formatter", "evaluation")
    graph.add_edge("evaluation", END)

    return graph.compile()


def run_deck_analysis_graph(deck_text: str) -> DeckAnalyzeResponse:
    """
    Entry point for the graph. Builds and runs it, returns the final response.

    LangGraph.invoke() runs all nodes in order, passing the accumulated
    state to each one. By the time it returns, every field in DeckAnalysisState
    has been populated by the appropriate node.
    """
    graph = _build_graph()

    initial_state: DeckAnalysisState = {
        "deck_text": deck_text,
        "rag_context": None,
        "company_analysis": None,
        "risk_analysis": None,
        "investor_memo": None,
        "final_response": None,
        "evaluation": None,
    }

    final_state = graph.invoke(initial_state)
    return final_state["final_response"]
