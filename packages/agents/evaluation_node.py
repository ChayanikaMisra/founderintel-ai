from packages.agents.state import DeckAnalysisState
from packages.evals.analysis_evaluator import evaluate_analysis_response


def evaluation_node(state: DeckAnalysisState) -> dict:
    """
    Node 6 — the final node in the graph, runs after response_formatter_node.
    Reads:  state["final_response"]
    Writes: state["final_response"] (with evaluation attached)
            state["evaluation"]     (the raw report, accessible in state)

    No LLM calls. All checks are rule-based and deterministic, so this
    node is free, fast, and always produces the same result for the same input.

    Why attach evaluation to final_response instead of keeping it separate?
    The API consumer receives final_response as the HTTP response body.
    Embedding evaluation there means quality signals arrive in a single
    response — no second request needed.
    """
    final_response = state["final_response"]
    report = evaluate_analysis_response(final_response)
    updated_response = final_response.model_copy(update={"evaluation": report})

    return {"final_response": updated_response, "evaluation": report}
