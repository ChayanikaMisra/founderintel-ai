# FounderIntel AI

An AI-powered startup pitch deck analysis platform.

> **Current status — Step 7 complete.** Every analysis response now includes a rule-based quality evaluation — 4 checks, an overall score, and a list of warnings — so callers can see how confident the AI was in its findings.

---

## Project Structure

```
founderintel-ai/
├── apps/
│   ├── api/
│   │   ├── main.py               # FastAPI app — routes + error handling
│   │   ├── requirements.txt
│   │   └── tests/
│   │       └── test_api.py       # All tests (mocked — no real API calls)
│   └── web/                      # Next.js frontend (placeholder)
├── packages/
│   ├── schemas/
│   │   ├── deck.py               # DeckAnalyzeRequest + DeckAnalyzeResponse
│   │   └── analysis.py           # RiskAnalysis + InvestorMemo (internal)
│   ├── services/
│   │   └── deck_analysis_service.py  # Validates API key + calls graph
│   ├── agents/                       # LangGraph workflow
│   │   ├── state.py                  # DeckAnalysisState TypedDict
│   │   ├── graph.py                  # Assembles + runs the 6-node graph
│   │   ├── company_analysis_node.py  # LLM call 1: extract company facts
│   │   ├── risk_analysis_node.py     # LLM call 2: identify risks
│   │   ├── investor_memo_node.py     # LLM call 3: synthesise VC memo
│   │   ├── response_formatter_node.py # Converts internal state → API shape
│   │   └── evaluation_node.py        # Rule-based quality scoring (no LLM)
│   ├── evals/                        # Evaluation layer (Step 7)
│   │   ├── evaluation_schemas.py     # EvaluationMetric + AnalysisEvaluationReport
│   │   ├── citation_coverage_eval.py # Check: are evidence strings present?
│   │   ├── unknown_field_eval.py     # Check: are values real, not "Unknown"?
│   │   ├── evidence_quality_eval.py  # Check: is evidence substantive?
│   │   ├── response_completeness_eval.py # Check: all 8 fields populated?
│   │   └── analysis_evaluator.py     # Aggregates all 4 checks into a report
│   ├── rag/                          # RAG pipeline
│   │   ├── chunker.py                # Split text into overlapping chunks
│   │   ├── embeddings.py             # OpenAI embedding calls
│   │   ├── vector_store.py           # In-memory cosine similarity search
│   │   ├── retriever.py              # Query → top-k chunks
│   │   └── rag_pipeline.py           # Orchestrates chunk→embed→retrieve
│   └── utils/
│       └── pdf_extractor.py          # PDF → text conversion
├── docs/
│   ├── architecture.md
│   ├── agentic_workflow.md           # Step 6 explainer
│   └── evaluation_layer.md           # Step 7 explainer
├── .env.example                  # Template — copy to .env and add your key
├── conftest.py                   # Adds project root to Python path for pytest
├── docker-compose.yml
└── README.md
```

---

## Local Setup

### 1. Create and activate a virtual environment

```bash
cd founderintel-ai

python3 -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows
```

### 2. Install dependencies

```bash
pip install -r apps/api/requirements.txt
```

### 3. Set up your API key

```bash
cp .env.example .env
```

Open `.env` and replace the placeholder with your real key:

```
OPENAI_API_KEY=sk-...
```

Get a key at https://platform.openai.com/api-keys.
The `.env` file is in `.gitignore` — it will never be committed.

### 4. Run the FastAPI server

```bash
# Run from the project root (founderintel-ai/)
uvicorn apps.api.main:app --reload
```

- API: http://127.0.0.1:8000
- Interactive docs (Swagger UI): http://127.0.0.1:8000/docs

### 5. Test the endpoints

**Health check:**
```bash
curl http://127.0.0.1:8000/health
```

**Analyze a pitch deck (replace the text with something realistic):**
```bash
curl -X POST http://127.0.0.1:8000/api/decks/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "deck_text": "Acme Corp is a B2B SaaS company building AI-powered inventory management for mid-market retailers. The global inventory management market is $5B. We are raising a $2M seed round to hire 3 engineers. We currently have 50 paying customers and $15k MRR growing 20% month over month."
  }'
```

**Upload a PDF for analysis:**
```bash
curl -X POST http://127.0.0.1:8000/api/decks/upload-analyze \
  -F "file=@sample_pitch_deck.pdf"
```

**Or use the Swagger UI at http://127.0.0.1:8000/docs** — both endpoints have "Try it out" buttons. The upload endpoint shows a file picker directly in the browser.

### 6. Run the tests

```bash
# Tests use mocked LLM calls — no API key needed
pytest apps/api/tests/ -v
```

---

## API Reference

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Liveness probe |
| `POST` | `/api/decks/analyze` | Analyze raw deck text with OpenAI |
| `POST` | `/api/decks/upload-analyze` | Upload a PDF, extract text, then analyze |

### POST /api/decks/analyze

**Request body:**
```json
{
  "deck_text": "string (required, non-empty)"
}
```

**Success response (200):** Each field has `value` + `evidence`. The response also includes an `evaluation` block with a quality score and per-check breakdown.
```json
{
  "company_name": {
    "value": "Acme Corp",
    "evidence": "Acme Corp is transforming inventory management for mid-market retailers."
  },
  "traction": {
    "value": "50 paying customers, $15k MRR",
    "evidence": "50 paying customers generating $15k in monthly recurring revenue"
  },
  "evaluation": {
    "overall_score": 0.875,
    "passed": true,
    "metrics": [
      { "name": "response_completeness", "score": 1.0,  "passed": true,  "details": "8/8 required fields are present and non-empty" },
      { "name": "citation_coverage",     "score": 1.0,  "passed": true,  "details": "8/8 fields have evidence citations" },
      { "name": "unknown_field_ratio",   "score": 1.0,  "passed": true,  "details": "0/8 fields have placeholder 'Unknown' values" },
      { "name": "evidence_quality",      "score": 0.5,  "passed": false, "details": "4/8 fields have substantive evidence (≥20 chars, not a mirror)" }
    ],
    "warnings": [
      "4/8 fields have substantive evidence (non-empty, ≥20 chars, not a mirror of value, not a placeholder)"
    ]
  }
}
```

**Error responses:**
| Status | Cause |
|--------|-------|
| `400` | Uploaded file is not a PDF (`/upload-analyze` only) |
| `422` | `deck_text` is missing or empty / PDF has no extractable text |
| `500` | `OPENAI_API_KEY` not set, or PDF could not be parsed |
| `502` | OpenAI API call failed (auth, rate limit, network) |

---

## What comes next

| Step | Feature |
|------|---------|
| ~~Step 1~~ | ✅ Project scaffold + placeholder endpoint |
| ~~Step 2~~ | ✅ OpenAI structured output + service layer |
| ~~Step 3~~ | ✅ PDF upload + text extraction |
| ~~Step 4/5~~ | ✅ Evidence-backed schema + RAG pipeline |
| ~~Step 6~~ | ✅ LangGraph agentic workflow — 6-node linear graph |
| ~~Step 7~~ | ✅ Evaluation layer — 4 rule-based quality checks per response |
| Step 8 | PostgreSQL persistence + richer API response (expose risk + memo) |
| Step 9 | Next.js frontend — UI for uploading decks |
| Step 10 | Auth + Docker + cloud deployment |
