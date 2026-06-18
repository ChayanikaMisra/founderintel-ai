"""
Tests for the rule-based evaluation layer.

Strategy:
- Test each evaluator in isolation with hand-crafted DeckAnalyzeResponse fixtures.
- Test the aggregator to verify score averaging and warning generation.
- No mocking needed — all evaluators are pure functions with no external calls.
"""
from pytest import approx

from packages.evals.analysis_evaluator import OVERALL_PASS_THRESHOLD, evaluate_analysis_response
from packages.evals.citation_coverage_eval import citation_coverage_eval
from packages.evals.evaluation_schemas import AnalysisEvaluationReport
from packages.evals.evidence_quality_eval import MIN_EVIDENCE_LENGTH, PASS_THRESHOLD as EVIDENCE_THRESHOLD
from packages.evals.evidence_quality_eval import evidence_quality_eval
from packages.evals.response_completeness_eval import response_completeness_eval
from packages.evals.unknown_field_eval import unknown_field_eval
from packages.schemas.deck import AnalysisField, DeckAnalyzeResponse


# ── Shared helpers ────────────────────────────────────────────────────────────

def _make_field(value: str = "Some value", evidence: str = "Some longer evidence string from the deck") -> AnalysisField:
    return AnalysisField(value=value, evidence=evidence)


def _make_full_response(**overrides) -> DeckAnalyzeResponse:
    """Build a DeckAnalyzeResponse where every field passes all quality checks by default."""
    defaults = {
        "company_name": _make_field("TechCorp", "TechCorp is building AI-powered reporting for B2B SaaS teams."),
        "industry": _make_field("B2B SaaS", "We serve the B2B SaaS market, targeting mid-size companies."),
        "stage": _make_field("Seed", "We are currently raising our seed round to expand the engineering team."),
        "problem": _make_field("Slow reporting", "Manual reporting takes 10+ hours per week and is highly error-prone."),
        "solution": _make_field("AI reports", "Our platform generates accurate reports automatically from raw data files."),
        "business_model": _make_field("SaaS subscription", "We charge $99 per team per month with an annual plan discount option."),
        "traction": _make_field("200 customers", "We have 200 paying customers and $20k MRR growing 15% month over month."),
        "funding_ask": _make_field("$2M seed", "We are raising a $2M seed round to hire 3 engineers and expand our sales team."),
    }
    defaults.update(overrides)
    return DeckAnalyzeResponse(**defaults)


GOOD_RESPONSE = _make_full_response()


# ── response_completeness_eval ────────────────────────────────────────────────

def test_completeness_passes_when_all_fields_have_values():
    metric = response_completeness_eval(GOOD_RESPONSE)
    assert metric.score == 1.0
    assert metric.passed is True
    assert metric.name == "response_completeness"


def test_completeness_fails_when_a_field_has_empty_value():
    bad = _make_full_response(company_name=_make_field("", "Some evidence here that is long enough to pass"))
    metric = response_completeness_eval(bad)
    assert metric.score < 1.0
    assert metric.passed is False


def test_completeness_score_reflects_fraction_of_complete_fields():
    # 7 of 8 fields have values; company_name is empty
    bad = _make_full_response(company_name=_make_field("", ""))
    metric = response_completeness_eval(bad)
    assert metric.score == approx(7 / 8)


# ── citation_coverage_eval ────────────────────────────────────────────────────

def test_citation_coverage_passes_when_all_have_evidence():
    metric = citation_coverage_eval(GOOD_RESPONSE)
    assert metric.score == 1.0
    assert metric.passed is True
    assert metric.name == "citation_coverage"


def test_citation_coverage_fails_when_no_evidence():
    no_evidence = _make_full_response(
        **{
            f: _make_field("Some value", "")
            for f in ["company_name", "industry", "stage", "problem",
                      "solution", "business_model", "traction", "funding_ask"]
        }
    )
    metric = citation_coverage_eval(no_evidence)
    assert metric.score == 0.0
    assert metric.passed is False


def test_citation_coverage_six_of_eight_passes_threshold():
    """6/8 = 0.75 should pass the 0.7 threshold."""
    response = _make_full_response(
        company_name=_make_field("TechCorp", ""),
        industry=_make_field("B2B SaaS", ""),
    )
    metric = citation_coverage_eval(response)
    assert metric.score == approx(6 / 8)
    assert metric.passed is True


def test_citation_coverage_four_of_eight_fails_threshold():
    """4/8 = 0.5 should fail the 0.7 threshold."""
    response = _make_full_response(
        company_name=_make_field("TechCorp", ""),
        industry=_make_field("B2B SaaS", ""),
        stage=_make_field("Seed", ""),
        problem=_make_field("Slow reporting", ""),
    )
    metric = citation_coverage_eval(response)
    assert metric.score == approx(4 / 8)
    assert metric.passed is False


# ── unknown_field_eval ────────────────────────────────────────────────────────

def test_unknown_field_eval_passes_when_no_placeholders():
    metric = unknown_field_eval(GOOD_RESPONSE)
    assert metric.score == 1.0
    assert metric.passed is True
    assert metric.name == "unknown_field_ratio"


def test_unknown_field_eval_detects_placeholder_values():
    response = _make_full_response(
        company_name=_make_field("Unknown", "No information found."),
        industry=_make_field("N/A", "Not mentioned in the deck."),
        stage=_make_field("Not specified", "Not provided anywhere."),
        problem=_make_field("Unknown", ""),
        solution=_make_field("Unknown", ""),
    )
    metric = unknown_field_eval(response)
    # 4 exact placeholder matches: "unknown" (×3), "n/a". "not specified" is NOT in the list.
    assert metric.score < 1.0


def test_unknown_field_eval_is_case_insensitive():
    response = _make_full_response(
        company_name=_make_field("UNKNOWN", "some evidence here for testing purposes"),
    )
    metric = unknown_field_eval(response)
    # 1 placeholder out of 8 → score = 7/8 → passes
    assert metric.score == approx(7 / 8)
    assert metric.passed is True


# ── evidence_quality_eval ─────────────────────────────────────────────────────

def test_evidence_quality_passes_with_substantive_evidence():
    metric = evidence_quality_eval(GOOD_RESPONSE)
    assert metric.score >= EVIDENCE_THRESHOLD
    assert metric.passed is True
    assert metric.name == "evidence_quality"


def test_evidence_quality_fails_when_all_evidence_too_short():
    short = _make_full_response(
        **{
            f: _make_field("Some value", "Short")
            for f in ["company_name", "industry", "stage", "problem",
                      "solution", "business_model", "traction", "funding_ask"]
        }
    )
    metric = evidence_quality_eval(short)
    assert metric.score == 0.0
    assert metric.passed is False


def test_evidence_quality_fails_mirror_evidence():
    """Evidence identical to value is treated as a non-answer."""
    mirror_text = "TechCorp is a B2B SaaS company building things"
    mirror = _make_full_response(
        company_name=_make_field(mirror_text, mirror_text),
    )
    metric = evidence_quality_eval(mirror)
    # All other 7 fields pass; company_name fails the mirror check
    assert metric.score == approx(7 / 8)


def test_evidence_quality_minimum_length_boundary():
    """Evidence of exactly MIN_EVIDENCE_LENGTH chars should pass the length check."""
    boundary_evidence = "a" * MIN_EVIDENCE_LENGTH
    boundary = _make_full_response(
        company_name=_make_field("TechCorp", boundary_evidence),
    )
    metric = evidence_quality_eval(boundary)
    assert metric.score == 1.0


# ── evaluate_analysis_response (aggregator) ───────────────────────────────────

def test_aggregator_returns_analysis_evaluation_report():
    report = evaluate_analysis_response(GOOD_RESPONSE)
    assert isinstance(report, AnalysisEvaluationReport)


def test_aggregator_has_four_metrics():
    report = evaluate_analysis_response(GOOD_RESPONSE)
    assert len(report.metrics) == 4


def test_aggregator_overall_score_is_mean_of_metric_scores():
    report = evaluate_analysis_response(GOOD_RESPONSE)
    expected = sum(m.score for m in report.metrics) / 4
    assert report.overall_score == approx(expected, abs=0.001)


def test_aggregator_passes_with_high_quality_response():
    report = evaluate_analysis_response(GOOD_RESPONSE)
    assert report.passed is True
    assert report.overall_score >= OVERALL_PASS_THRESHOLD


def test_aggregator_warnings_match_failing_metrics():
    report = evaluate_analysis_response(GOOD_RESPONSE)
    failing_count = sum(1 for m in report.metrics if not m.passed)
    assert len(report.warnings) == failing_count


def test_aggregator_all_four_metric_names_present():
    report = evaluate_analysis_response(GOOD_RESPONSE)
    names = {m.name for m in report.metrics}
    assert names == {
        "response_completeness",
        "citation_coverage",
        "unknown_field_ratio",
        "evidence_quality",
    }


def test_aggregator_scores_bounded_between_zero_and_one():
    report = evaluate_analysis_response(GOOD_RESPONSE)
    assert 0.0 <= report.overall_score <= 1.0
    for metric in report.metrics:
        assert 0.0 <= metric.score <= 1.0
