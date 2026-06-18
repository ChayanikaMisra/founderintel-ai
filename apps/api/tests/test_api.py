from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from apps.api.main import app
from packages.schemas.deck import AnalysisField, DeckAnalyzeResponse

client = TestClient(app)

# ── Shared fixtures ───────────────────────────────────────────────────────────

FAKE_ANALYSIS = DeckAnalyzeResponse(
    company_name=AnalysisField(value="TechCorp", evidence="We are TechCorp, a B2B SaaS company"),
    industry=AnalysisField(value="B2B SaaS", evidence="serving the B2B SaaS market"),
    stage=AnalysisField(value="Seed", evidence="currently raising our seed round"),
    problem=AnalysisField(value="Teams waste hours on manual reporting", evidence="Manual reporting takes 10+ hours per week"),
    solution=AnalysisField(value="AI-generated reports from raw data", evidence="Our AI automates report generation"),
    business_model=AnalysisField(value="$99/month per team", evidence="subscription at $99 per team per month"),
    traction=AnalysisField(value="200 paying customers, $20k MRR", evidence="200 customers and $20k in MRR"),
    funding_ask=AnalysisField(value="$2M seed round", evidence="Raising $2M to scale engineering and sales"),
)


# ── /health ───────────────────────────────────────────────────────────────────

def test_health_returns_ok():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "founderintel-api"}


# ── POST /api/decks/analyze — input validation ────────────────────────────────

def test_analyze_deck_missing_field_returns_422():
    response = client.post("/api/decks/analyze", json={})
    assert response.status_code == 422


def test_analyze_deck_empty_text_returns_422():
    response = client.post("/api/decks/analyze", json={"deck_text": ""})
    assert response.status_code == 422


# ── POST /api/decks/analyze — missing API key ─────────────────────────────────

def test_analyze_deck_missing_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    response = client.post("/api/decks/analyze", json={"deck_text": "Some pitch deck text"})
    assert response.status_code == 500
    assert "OPENAI_API_KEY" in response.json()["detail"]


# ── POST /api/decks/analyze — graph flow (mocked) ────────────────────────────

def test_analyze_deck_calls_graph_and_returns_result(monkeypatch):
    """
    Step 6: the service now delegates to run_deck_analysis_graph.
    We mock the graph function itself — the graph's internal nodes have
    their own tests in test_agent.py.

    This is simpler than the Step 5 test which had to mock build_deck_context
    AND OpenAI. Now we mock a single boundary.
    """
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    with patch(
        "packages.services.deck_analysis_service.run_deck_analysis_graph",
        return_value=FAKE_ANALYSIS,
    ) as mock_graph:
        response = client.post(
            "/api/decks/analyze",
            json={"deck_text": "TechCorp is a B2B SaaS company..."},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["company_name"]["value"] == "TechCorp"
    assert data["industry"]["value"] == "B2B SaaS"
    assert "evidence" in data["company_name"]
    mock_graph.assert_called_once_with("TechCorp is a B2B SaaS company...")


# ── POST /api/decks/upload-analyze — file type validation ────────────────────

def test_upload_non_pdf_returns_400():
    response = client.post(
        "/api/decks/upload-analyze",
        files={"file": ("notes.txt", b"this is not a pdf", "text/plain")},
    )
    assert response.status_code == 400
    assert "PDF" in response.json()["detail"]


# ── POST /api/decks/upload-analyze — PDF content errors ──────────────────────

def test_upload_pdf_with_no_text_returns_422():
    with patch("packages.utils.pdf_extractor.extract_text_from_pdf") as mock_extract:
        mock_extract.side_effect = ValueError("No extractable text found in this PDF.")
        response = client.post(
            "/api/decks/upload-analyze",
            files={"file": ("scanned.pdf", b"fake-pdf-bytes", "application/pdf")},
        )
    assert response.status_code == 422
    assert "No extractable text" in response.json()["detail"]


def test_upload_corrupt_pdf_returns_500():
    with patch("packages.utils.pdf_extractor.extract_text_from_pdf") as mock_extract:
        mock_extract.side_effect = RuntimeError("Could not parse the PDF file.")
        response = client.post(
            "/api/decks/upload-analyze",
            files={"file": ("corrupt.pdf", b"bad-bytes", "application/pdf")},
        )
    assert response.status_code == 500


# ── POST /api/decks/upload-analyze — full happy path ─────────────────────────

def test_upload_valid_pdf_returns_analysis(monkeypatch):
    """
    Tests that the upload route correctly passes bytes → text → service.
    Mocks the service boundary so the test doesn't need API keys.
    """
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    with patch(
        "packages.utils.pdf_extractor.extract_text_from_pdf",
        return_value="TechCorp pitch deck text...",
    ) as mock_extract, patch(
        "packages.services.deck_analysis_service.analyze_deck",
        return_value=FAKE_ANALYSIS,
    ) as mock_analyze:
        response = client.post(
            "/api/decks/upload-analyze",
            files={"file": ("deck.pdf", b"fake-pdf-bytes", "application/pdf")},
        )

    assert response.status_code == 200
    assert response.json()["company_name"]["value"] == "TechCorp"
    mock_extract.assert_called_once_with(b"fake-pdf-bytes")
    mock_analyze.assert_called_once_with("TechCorp pitch deck text...")
