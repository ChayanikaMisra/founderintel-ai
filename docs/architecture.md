# Architecture Notes

## Step 1 — Foundation

### Request flow (current)

```
Client (curl / browser / test)
  │
  │  POST /api/decks/analyze
  │  Body: { "deck_text": "..." }
  │
  ▼
FastAPI — apps/api/main.py
  │  Pydantic validates the request body against DeckAnalyzeRequest.
  │  If a required field is missing or the wrong type, FastAPI returns 422
  │  automatically — we don't write that error handling ourselves.
  │
  ▼
Route handler: analyze_deck()
  │  Step 1: returns a hardcoded DeckAnalyzeResponse.
  │  Pydantic serializes it to JSON.
  │
  ▼
Client receives structured JSON
```

### Why this folder layout?

**`apps/` vs `packages/`**  
`apps/` holds runnable applications (the API, the frontend).  
`packages/` holds shared code that multiple apps can import.  
This separation means schemas and business logic are never duplicated.

**Schemas in `packages/schemas/`**  
The request/response contract lives in one place.  
When we add a CLI tool, a second microservice, or auto-generate TypeScript
types for the frontend, they all import from the same `DeckAnalyzeRequest`
and `DeckAnalyzeResponse` — no drift.

**Placeholder endpoint first**  
Locking in the response shape before wiring up an LLM means:
- Tests can run in CI without API keys
- The frontend can be built against a known contract
- When the LLM integration lands, only the handler body changes

---

## Planned evolution

```
Step 2 — LLM integration
  apps/api/main.py  →  packages/services/deck_analyzer.py
                              └── calls Claude API (Anthropic SDK)

Step 3 — Persistence
  Add PostgreSQL + SQLAlchemy
  Store each analysis so users can retrieve history

Step 4 — Frontend
  Next.js app in apps/web/ consumes the API

Step 5 — Auth + deployment
  JWT auth, Docker, cloud deploy
```
