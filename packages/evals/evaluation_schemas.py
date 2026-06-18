from pydantic import BaseModel, Field

# The 8 fields that every DeckAnalyzeResponse must contain.
# Defined here so every evaluator references the same authoritative list.
ANALYSIS_FIELDS = [
    "company_name",
    "industry",
    "stage",
    "problem",
    "solution",
    "business_model",
    "traction",
    "funding_ask",
]


class EvaluationMetric(BaseModel):
    """Result of a single rule-based check."""
    name: str
    score: float = Field(ge=0.0, le=1.0)  # 0.0 = worst, 1.0 = best
    passed: bool
    details: str  # human-readable explanation of the score


class AnalysisEvaluationReport(BaseModel):
    """
    Aggregated quality report for one deck analysis.
    Attached to DeckAnalyzeResponse so API consumers get a confidence signal.

    overall_score is the mean of all metric scores.
    passed is True when overall_score >= 0.7.
    warnings lists the details of every metric that did not pass.
    """
    overall_score: float = Field(ge=0.0, le=1.0)
    passed: bool
    metrics: list[EvaluationMetric]
    warnings: list[str]
