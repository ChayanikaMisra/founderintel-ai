"""
Response completeness: are all 8 required fields present and non-empty?

This is the strictest check — a score below 1.0 means the response is
structurally incomplete. It should only fail if the LLM returns a malformed
response or a field contains an empty string value.
Pass threshold: 1.0 (every field must be present and non-empty).
"""
from packages.evals.evaluation_schemas import ANALYSIS_FIELDS, EvaluationMetric
from packages.schemas.deck import DeckAnalyzeResponse


def response_completeness_eval(response: DeckAnalyzeResponse) -> EvaluationMetric:
    complete_count = sum(
        1
        for field_name in ANALYSIS_FIELDS
        if getattr(response, field_name, None) is not None
        and getattr(response, field_name).value.strip()
    )

    score = complete_count / len(ANALYSIS_FIELDS)
    passed = score == 1.0  # strict: every field must be populated

    return EvaluationMetric(
        name="response_completeness",
        score=round(score, 3),
        passed=passed,
        details=f"{complete_count}/{len(ANALYSIS_FIELDS)} required fields are present and non-empty",
    )
