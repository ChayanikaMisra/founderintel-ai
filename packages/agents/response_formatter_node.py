from packages.agents.state import DeckAnalysisState


def response_formatter_node(state: DeckAnalysisState) -> dict:
    """
    Node 5 — the final node in the graph.
    Reads: state["company_analysis"]
    Writes: state["final_response"]

    Why have a dedicated formatter node?
    This is the single place where internal graph state gets converted into
    the public API response. Right now it simply passes company_analysis through.
    In a future step, this node could merge company_analysis + risk_analysis +
    investor_memo into a richer response — without changing any other node.
    The API contract stays stable; only this node changes.
    """
    return {"final_response": state["company_analysis"]}
