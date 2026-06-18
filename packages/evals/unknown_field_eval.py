"""
Unknown field ratio: what fraction of fields contain a real extracted value
rather than a placeholder like "Unknown" or "N/A"?

When the LLM cannot find information in the deck, it returns placeholder
strings instead of leaving the field empty. A high ratio of placeholders
signals either a weak deck or a poor retrieval pass.
Pass threshold: 0.6 (at most 3 of 8 fields may be placeholder values).
"""
from packages.evals.evaluation_schemas import ANALYSIS_FIELDS, EvaluationMetric
from packages.schemas.deck import DeckAnalyzeResponse

PASS_THRESHOLD = 0.6

_PLACEHOLDER_VALUES = frozenset({
    "unknown",
    "n/a",
    "not found",
    "not mentioned",
    "not specified",
    "not available",
    "not provided",
    "none",
})


def unknown_field_eval(response: DeckAnalyzeResponse) -> EvaluationMetric:
    unknown_count = sum(
        1
        for field_name in ANALYSIS_FIELDS
        if getattr(response, field_name).value.strip().lower() in _PLACEHOLDER_VALUES
    )

    known_count = len(ANALYSIS_FIELDS) - unknown_count
    score = known_count / len(ANALYSIS_FIELDS)
    passed = score >= PASS_THRESHOLD

    return EvaluationMetric(
        name="unknown_field_ratio",
        score=round(score, 3),
        passed=passed,
        details=f"{unknown_count}/{len(ANALYSIS_FIELDS)} fields have placeholder 'Unknown' values",
    )
