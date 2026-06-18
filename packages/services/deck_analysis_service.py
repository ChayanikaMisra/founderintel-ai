import os

from packages.agents.graph import run_deck_analysis_graph
from packages.schemas.deck import DeckAnalyzeResponse


def analyze_deck(deck_text: str) -> DeckAnalyzeResponse:
    """
    Public entry point for deck analysis.

    Step 6 change: this function no longer contains any RAG or LLM logic.
    All of that now lives inside the LangGraph nodes. This function's only
    jobs are:
      1. Validate the API key early so the error message is clear.
      2. Delegate everything else to the graph.

    Why keep this wrapper at all?
    The route handlers in main.py depend on this function, not on the graph
    directly. Keeping the wrapper means the API layer stays unchanged — only
    the internals evolve.
    """
    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError(
            "OPENAI_API_KEY environment variable is not set. "
            "Copy .env.example to .env and add your key."
        )

    return run_deck_analysis_graph(deck_text)
