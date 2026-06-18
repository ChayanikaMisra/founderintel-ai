from pydantic import BaseModel

from packages.schemas.deck import AnalysisField


class RiskAnalysis(BaseModel):
    """
    Risk evaluation across five dimensions.
    Produced by risk_analysis_node — kept separate from company analysis
    so the LLM can focus exclusively on what could go wrong.
    """
    market_risk: AnalysisField
    product_risk: AnalysisField
    business_model_risk: AnalysisField
    traction_risk: AnalysisField
    funding_risk: AnalysisField


class InvestorMemo(BaseModel):
    """
    A short VC-style memo synthesizing company analysis + risk assessment.
    Produced by investor_memo_node.
    """
    summary: str
    strengths: list[str]
    concerns: list[str]
    recommendation: str
