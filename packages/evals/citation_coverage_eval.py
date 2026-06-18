"""
Citation coverage: what fraction of the 8 analysis fields have non-empty evidence?

A response that provides zero evidence is not trustworthy — the investor
has no way to verify the AI's claims against the original deck text.
Pass threshold: 0.7 (at least 6 of 8 fields must have evidence).
"""
from packages.evals.evaluation_schemas import ANALYSIS_FIELDS, EvaluationMetric
from packages.schemas.deck import DeckAnalyzeResponse

PASS_THRESHOLD = 0.7


def citation_coverage_eval(response: DeckAnalyzeResponse) -> EvaluationMetric:
    fields_with_evidence = sum(
        1
        for field_name in ANALYSIS_FIELDS
        if getattr(response, field_name).evidence.strip()
    )

    score = fields_with_evidence / len(ANALYSIS_FIELDS)
    passed = score >= PASS_THRESHOLD

    return EvaluationMetric(
        name="citation_coverage",
        score=round(score, 3),
        passed=passed,
        details=f"{fields_with_evidence}/{len(ANALYSIS_FIELDS)} fields have evidence citations",
    )
