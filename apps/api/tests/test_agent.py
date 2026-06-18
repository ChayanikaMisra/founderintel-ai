"""
Tests for the LangGraph agentic workflow.

Strategy:
- Node tests: call each node function directly with a fake state dict.
  No HTTP layer, no graph machinery needed.
- Graph test: run the full graph with every external call mocked.

Why call node functions directly?
A node is just a Python function: (state: dict) -> dict.
We can test it without LangGraph at all — pass in a fake state, check the output.
This is fast, simple, and doesn't require understanding graph internals.
"""
from unittest.mock import MagicMock, patch

from packages.agents.company_analysis_node import company_analysis_node
from packages.agents.evaluation_node import evaluation_node
from packages.agents.graph import run_deck_analysis_graph
from packages.agents.investor_memo_node import investor_memo_node
from packages.agents.response_formatter_node import response_formatter_node
from packages.agents.risk_analysis_node import risk_analysis_node
from packages.evals.evaluation_schemas import AnalysisEvaluationReport
from packages.rag.rag_pipeline import DeckRAGContext
from packages.schemas.analysis import InvestorMemo, RiskAnalysis
from packages.schemas.deck import AnalysisField, DeckAnalyzeResponse

# ── Shared test fixtures ──────────────────────────────────────────────────────

FAKE_RAG_CONTEXT = DeckRAGContext(
    company_overview="TechCorp is a B2B SaaS company building AI-powered reporting.",
    problem="Manual reporting takes 10+ hours per week and is error-prone.",
    solution="Our platform generates accurate reports from raw data automatically.",
    business_model="$99 per team per month. Annual plan at 20% discount.",
    traction="200 paying customers. $20k MRR. Growing 15% month over month.",
    funding="Raising a $2M seed round to hire 3 engineers and expand sales.",
)

FAKE_ANALYSIS = DeckAnalyzeResponse(
    company_name=AnalysisField(value="TechCorp", evidence="We are TechCorp"),
    industry=AnalysisField(value="B2B SaaS", evidence="B2B SaaS market"),
    stage=AnalysisField(value="Seed", evidence="raising seed round"),
    problem=AnalysisField(value="Manual reporting is slow", evidence="takes 10+ hours"),
    solution=AnalysisField(value="AI report generation", evidence="generates reports automatically"),
    business_model=AnalysisField(value="$99/month per team", evidence="$99 per team"),
    traction=AnalysisField(value="200 customers, $20k MRR", evidence="200 paying customers"),
    funding_ask=AnalysisField(value="$2M seed", evidence="Raising $2M seed round"),
)

FAKE_RISK = RiskAnalysis(
    market_risk=AnalysisField(value="Crowded market", evidence="many incumbents"),
    product_risk=AnalysisField(value="Early product maturity", evidence="v1 released recently"),
    business_model_risk=AnalysisField(value="Low price point", evidence="$99/month may be too low"),
    traction_risk=AnalysisField(value="MRR growth unproven", evidence="only 3 months of data"),
    funding_risk=AnalysisField(value="Raise may be too small", evidence="$2M for 18 months"),
)

FAKE_MEMO = InvestorMemo(
    summary="TechCorp automates reporting for B2B SaaS teams.",
    strengths=["Strong early traction", "Clear problem-solution fit"],
    concerns=["Crowded market", "Price point may be too low"],
    recommendation="Soft Yes — revisit after next quarter's metrics.",
)

# A full state dict — used as starting point for individual node tests
BASE_STATE = {
    "deck_text": "TechCorp pitch deck text...",
    "rag_context": FAKE_RAG_CONTEXT,
    "company_analysis": FAKE_ANALYSIS,
    "risk_analysis": FAKE_RISK,
    "investor_memo": FAKE_MEMO,
    "final_response": FAKE_ANALYSIS,
    "evaluation": None,
}


# ── company_analysis_node ─────────────────────────────────────────────────────

def test_company_analysis_node_returns_deck_analyze_response(monkeypatch):
    """
    Call the node directly with a fake state.
    Mock OpenAI so no real API call is made.
    Verify the node returns {"company_analysis": <DeckAnalyzeResponse>}.
    """
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    mock_llm_response = MagicMock()
    mock_llm_response.choices[0].message.parsed = FAKE_ANALYSIS

    state = {**BASE_STATE, "company_analysis": None}

    with patch("packages.agents.company_analysis_node.OpenAI") as mock_openai:
        mock_openai.return_value.beta.chat.completions.parse.return_value = mock_llm_response
        result = company_analysis_node(state)

    assert "company_analysis" in result
    assert isinstance(result["company_analysis"], DeckAnalyzeResponse)
    assert result["company_analysis"].company_name.value == "TechCorp"


def test_company_analysis_node_only_updates_its_key(monkeypatch):
    """A node should return only the keys it's responsible for."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    mock_llm_response = MagicMock()
    mock_llm_response.choices[0].message.parsed = FAKE_ANALYSIS

    with patch("packages.agents.company_analysis_node.OpenAI") as mock_openai:
        mock_openai.return_value.beta.chat.completions.parse.return_value = mock_llm_response
        result = company_analysis_node(BASE_STATE)

    assert list(result.keys()) == ["company_analysis"]


# ── risk_analysis_node ────────────────────────────────────────────────────────

def test_risk_analysis_node_returns_risk_analysis(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    mock_llm_response = MagicMock()
    mock_llm_response.choices[0].message.parsed = FAKE_RISK

    state = {**BASE_STATE, "risk_analysis": None}

    with patch("packages.agents.risk_analysis_node.OpenAI") as mock_openai:
        mock_openai.return_value.beta.chat.completions.parse.return_value = mock_llm_response
        result = risk_analysis_node(state)

    assert "risk_analysis" in result
    assert isinstance(result["risk_analysis"], RiskAnalysis)
    assert result["risk_analysis"].market_risk.value == "Crowded market"


def test_risk_analysis_node_only_updates_its_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    mock_llm_response = MagicMock()
    mock_llm_response.choices[0].message.parsed = FAKE_RISK

    with patch("packages.agents.risk_analysis_node.OpenAI") as mock_openai:
        mock_openai.return_value.beta.chat.completions.parse.return_value = mock_llm_response
        result = risk_analysis_node(BASE_STATE)

    assert list(result.keys()) == ["risk_analysis"]


# ── investor_memo_node ────────────────────────────────────────────────────────

def test_investor_memo_node_returns_investor_memo(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    mock_llm_response = MagicMock()
    mock_llm_response.choices[0].message.parsed = FAKE_MEMO

    state = {**BASE_STATE, "investor_memo": None}

    with patch("packages.agents.investor_memo_node.OpenAI") as mock_openai:
        mock_openai.return_value.beta.chat.completions.parse.return_value = mock_llm_response
        result = investor_memo_node(state)

    assert "investor_memo" in result
    assert isinstance(result["investor_memo"], InvestorMemo)
    assert "Strong early traction" in result["investor_memo"].strengths


def test_investor_memo_node_only_updates_its_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    mock_llm_response = MagicMock()
    mock_llm_response.choices[0].message.parsed = FAKE_MEMO

    with patch("packages.agents.investor_memo_node.OpenAI") as mock_openai:
        mock_openai.return_value.beta.chat.completions.parse.return_value = mock_llm_response
        result = investor_memo_node(BASE_STATE)

    assert list(result.keys()) == ["investor_memo"]


# ── response_formatter_node ───────────────────────────────────────────────────

def test_response_formatter_sets_final_response():
    """
    This node has no external dependencies — no mocking needed.
    It just reads company_analysis from state and writes it as final_response.
    """
    state = {**BASE_STATE, "final_response": None}
    result = response_formatter_node(state)

    assert "final_response" in result
    assert result["final_response"] == FAKE_ANALYSIS


def test_response_formatter_only_updates_its_key():
    result = response_formatter_node(BASE_STATE)
    assert list(result.keys()) == ["final_response"]


# ── evaluation_node ──────────────────────────────────────────────────────────

def test_evaluation_node_attaches_report_to_final_response():
    """
    evaluation_node has no LLM calls — call it directly with no mocking.
    It should return final_response with a non-None evaluation attached.
    """
    result = evaluation_node(BASE_STATE)

    assert "final_response" in result
    assert "evaluation" in result

    updated_response = result["final_response"]
    assert isinstance(updated_response, DeckAnalyzeResponse)
    assert updated_response.evaluation is not None
    assert isinstance(updated_response.evaluation, AnalysisEvaluationReport)


def test_evaluation_node_report_has_four_metrics():
    result = evaluation_node(BASE_STATE)
    report = result["evaluation"]
    assert isinstance(report, AnalysisEvaluationReport)
    assert len(report.metrics) == 4


def test_evaluation_node_scores_are_between_zero_and_one():
    result = evaluation_node(BASE_STATE)
    report = result["evaluation"]
    assert 0.0 <= report.overall_score <= 1.0
    for metric in report.metrics:
        assert 0.0 <= metric.score <= 1.0


def test_evaluation_node_only_updates_its_keys():
    result = evaluation_node(BASE_STATE)
    assert set(result.keys()) == {"final_response", "evaluation"}


# ── full graph (end-to-end with mocks) ───────────────────────────────────────

def test_graph_returns_deck_analyze_response(monkeypatch):
    """
    Run the complete graph with all external calls mocked.

    We mock:
    1. build_deck_context (inside graph._build_rag_context_node) — skips RAG
    2. OpenAI in each LLM node — skips real API calls

    This proves the graph wires nodes together correctly and the final
    state["final_response"] is a valid DeckAnalyzeResponse.
    """
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    def _make_llm_mock(parsed_value):
        mock = MagicMock()
        mock.return_value.beta.chat.completions.parse.return_value.choices[0].message.parsed = parsed_value
        return mock

    with patch("packages.agents.graph.build_deck_context", return_value=FAKE_RAG_CONTEXT), \
         patch("packages.agents.company_analysis_node.OpenAI", _make_llm_mock(FAKE_ANALYSIS)), \
         patch("packages.agents.risk_analysis_node.OpenAI", _make_llm_mock(FAKE_RISK)), \
         patch("packages.agents.investor_memo_node.OpenAI", _make_llm_mock(FAKE_MEMO)):

        result = run_deck_analysis_graph("TechCorp pitch deck text...")

    assert isinstance(result, DeckAnalyzeResponse)
    assert result.company_name.value == "TechCorp"
    assert result.traction.value == "200 customers, $20k MRR"
    # evaluation_node runs after response_formatter with no LLM calls,
    # so the final response always carries a quality report.
    assert result.evaluation is not None
    assert isinstance(result.evaluation, AnalysisEvaluationReport)
