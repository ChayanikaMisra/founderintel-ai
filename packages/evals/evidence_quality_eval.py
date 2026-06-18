"""
Evidence quality: does the evidence string look like a real quote from the deck?

Three rule-based disqualifiers (no LLM needed):
  1. Empty — no evidence was provided at all.
  2. Too short — under 20 chars is almost certainly a non-answer.
  3. Mirror value — evidence identical to value means the LLM just copied the
     answer instead of citing source text.
  4. Generic filler — strings like "No evidence" or "Not found".

A field passes if it clears all four checks.
Pass threshold: 0.6 (at least 5 of 8 fields must have substantive evidence).
"""
from packages.evals.evaluation_schemas import ANALYSIS_FIELDS, EvaluationMetric
from packages.schemas.deck import DeckAnalyzeResponse

PASS_THRESHOLD = 0.6
MIN_EVIDENCE_LENGTH = 20

_GENERIC_EVIDENCE = frozenset({
    "not found",
    "no evidence",
    "unknown",
    "n/a",
    "none",
    "not available",
    "not provided",
    "no information",
    "not mentioned",
    "not specified",
})


def _evidence_is_substantive(value: str, evidence: str) -> bool:
    evidence = evidence.strip()
    if not evidence:
        return False
    if len(evidence) < MIN_EVIDENCE_LENGTH:
        return False
    if evidence.lower() == value.strip().lower():
        return False
    if evidence.lower() in _GENERIC_EVIDENCE:
        return False
    return True


def evidence_quality_eval(response: DeckAnalyzeResponse) -> EvaluationMetric:
    passing_count = sum(
        1
        for field_name in ANALYSIS_FIELDS
        if _evidence_is_substantive(
            getattr(response, field_name).value,
            getattr(response, field_name).evidence,
        )
    )

    score = passing_count / len(ANALYSIS_FIELDS)
    passed = score >= PASS_THRESHOLD

    return EvaluationMetric(
        name="evidence_quality",
        score=round(score, 3),
        passed=passed,
        details=(
            f"{passing_count}/{len(ANALYSIS_FIELDS)} fields have substantive evidence "
            f"(non-empty, ≥{MIN_EVIDENCE_LENGTH} chars, not a mirror of value, not a placeholder)"
        ),
    )
