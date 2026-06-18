"""
Top-level evaluator: runs all rule-based checks and aggregates the results.

No LLM calls are made here. All checks are deterministic and fast.
The evaluation runs as the final node in the LangGraph pipeline,
so every API response automatically includes a quality score.
"""
from packages.evals.citation_coverage_eval import citation_coverage_eval
from packages.evals.evaluation_schemas import AnalysisEvaluationReport
from packages.evals.evidence_quality_eval import evidence_quality_eval
from packages.evals.response_completeness_eval import response_completeness_eval
from packages.evals.unknown_field_eval import unknown_field_eval
from packages.schemas.deck import DeckAnalyzeResponse

OVERALL_PASS_THRESHOLD = 0.7


def evaluate_analysis_response(response: DeckAnalyzeResponse) -> AnalysisEvaluationReport:
    """
    Run all 4 evaluators and return an aggregated AnalysisEvaluationReport.

    Scoring:
    - Each evaluator returns a score between 0.0 and 1.0.
    - overall_score is the unweighted mean of all four scores.
    - passed is True when overall_score >= 0.7.
    - warnings collects the details string of every failing metric so the
      caller can surface actionable feedback without inspecting each metric.
    """
    metrics = [
        response_completeness_eval(response),
        citation_coverage_eval(response),
        unknown_field_eval(response),
        evidence_quality_eval(response),
    ]

    overall_score = sum(m.score for m in metrics) / len(metrics)
    passed = overall_score >= OVERALL_PASS_THRESHOLD
    warnings = [m.details for m in metrics if not m.passed]

    return AnalysisEvaluationReport(
        overall_score=round(overall_score, 3),
        passed=passed,
        metrics=metrics,
        warnings=warnings,
    )
