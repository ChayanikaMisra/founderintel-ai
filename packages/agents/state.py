from typing import Optional
from typing import TypedDict

from packages.evals.evaluation_schemas import AnalysisEvaluationReport
from packages.rag.rag_pipeline import DeckRAGContext
from packages.schemas.analysis import InvestorMemo, RiskAnalysis
from packages.schemas.deck import DeckAnalyzeResponse


class DeckAnalysisState(TypedDict):
    """
    The shared whiteboard for the entire LangGraph workflow.

    How LangGraph uses this:
    - The full state dict is passed into every node function as input.
    - Each node returns a dict containing ONLY the keys it wants to update.
    - LangGraph merges those updates back into the state before the next node runs.

    Example:
      company_analysis_node receives the full state,
      reads  state["rag_context"],
      writes {"company_analysis": <DeckAnalyzeResponse>}.
      LangGraph merges this so risk_analysis_node sees company_analysis populated.

    Fields start as None and get filled in as each node runs.
    """
    deck_text: str
    rag_context: Optional[DeckRAGContext]
    company_analysis: Optional[DeckAnalyzeResponse]
    risk_analysis: Optional[RiskAnalysis]
    investor_memo: Optional[InvestorMemo]
    final_response: Optional[DeckAnalyzeResponse]
    evaluation: Optional[AnalysisEvaluationReport]
