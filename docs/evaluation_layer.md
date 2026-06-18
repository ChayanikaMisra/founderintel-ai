# Evaluation Layer — Step 7

## What problem does this solve?

The LLM can return a structurally-valid `DeckAnalyzeResponse` that is still low quality:
- Every field filled with "Unknown"
- Evidence strings that are one word long
- Fields that just repeat the value rather than citing source text

Without an evaluation layer, the API caller has no way to distinguish a thorough analysis
from a poor one. The evaluation layer attaches a quality score to every response so callers
can filter, flag, or re-run analyses automatically.

---

## Why rule-based instead of LLM-as-judge?

LLM-as-judge (asking a second LLM "was this analysis good?") is a valid technique, but it:
- Costs extra tokens on every request
- Is non-deterministic (same input → different score each run)
- Makes tests hard to write (you'd need to mock the judge too)
- Adds latency

Rule-based checks are:
- **Free** — no extra API calls
- **Deterministic** — same input always produces the same score
- **Fast** — runs in microseconds
- **Easy to test** — pure functions, no mocking

You add LLM-as-judge later when you need judgment the rules can't express.
Start with rules.

---

## The four evaluators

### 1. Response Completeness (`response_completeness_eval`)

**Question:** Are all 8 required fields present and non-empty?

**Score:** `complete_fields / 8`

**Pass threshold:** `1.0` — strict. A score below 1.0 means the response is
structurally incomplete.

**When it fails:** The LLM returned an empty string for a field value. This should
be rare with structured output, but can happen with very sparse decks.

---

### 2. Citation Coverage (`citation_coverage_eval`)

**Question:** What fraction of fields have a non-empty evidence string?

**Score:** `fields_with_evidence / 8`

**Pass threshold:** `0.7` (at least 6 of 8 fields must have evidence)

**When it fails:** The LLM is setting evidence to empty strings instead of quoting
source text. This usually means the RAG retrieval pass didn't return relevant chunks
for those fields, or the prompt needs to be more explicit about requiring evidence.

---

### 3. Unknown Field Ratio (`unknown_field_eval`)

**Question:** How many fields have real extracted values vs. placeholder strings
like "Unknown", "N/A", or "Not found"?

**Score:** `(8 - placeholder_count) / 8`

**Pass threshold:** `0.6` (at most 3 of 8 fields may be placeholders)

**When it fails:** The deck is sparse — not enough text to extract key information.
This is a signal about the deck quality, not an AI failure. You might surface this
to the user: "We couldn't find traction data in this deck."

---

### 4. Evidence Quality (`evidence_quality_eval`)

**Question:** Does each evidence string look like a real quote from the deck?

A field passes all three disqualifiers:
1. Evidence is non-empty
2. Evidence is at least 20 characters (single words or phrases are not real quotes)
3. Evidence is not identical to the value (LLM copied the answer instead of citing)
4. Evidence is not a generic filler phrase ("No evidence found", etc.)

**Score:** `qualifying_fields / 8`

**Pass threshold:** `0.6` (at least 5 of 8 fields must have substantive evidence)

**When it fails:** The LLM is quoting itself rather than the deck. Look at the
evidence quality prompt in `company_analysis_node.py` and make it more explicit
about requiring verbatim text from the retrieved chunks.

---

## Aggregation

`evaluate_analysis_response()` in `analysis_evaluator.py`:
1. Runs all 4 evaluators
2. `overall_score = mean(metric.score for metric in metrics)`
3. `passed = overall_score >= 0.7`
4. `warnings = [metric.details for metric in metrics if not metric.passed]`

The `warnings` list gives callers actionable feedback without having to inspect
individual metrics: `["3/8 fields have placeholder 'Unknown' values"]`.

---

## Where it runs in the graph

```
build_rag_context
    → company_analysis     (LLM call 1)
    → risk_analysis        (LLM call 2)
    → investor_memo        (LLM call 3)
    → response_formatter   (no LLM — converts state to API shape)
    → evaluation           (no LLM — runs 4 rule-based checks)
    → END
```

`evaluation_node` reads `state["final_response"]`, runs `evaluate_analysis_response()`,
and returns two state updates:
- `final_response` — same response with `evaluation` attached
- `evaluation` — the raw `AnalysisEvaluationReport`, accessible separately in state

---

## API response

Every `POST /api/decks/analyze` response now includes an `evaluation` block:

```json
{
  "company_name": { "value": "TechCorp", "evidence": "..." },
  ...
  "evaluation": {
    "overall_score": 0.875,
    "passed": true,
    "metrics": [
      { "name": "response_completeness", "score": 1.0, "passed": true, "details": "8/8 required fields are present and non-empty" },
      { "name": "citation_coverage",     "score": 1.0, "passed": true, "details": "8/8 fields have evidence citations" },
      { "name": "unknown_field_ratio",   "score": 1.0, "passed": true, "details": "0/8 fields have placeholder 'Unknown' values" },
      { "name": "evidence_quality",      "score": 0.5,  "passed": false, "details": "4/8 fields have substantive evidence (...)" }
    ],
    "warnings": [
      "4/8 fields have substantive evidence (non-empty, ≥20 chars, not a mirror of value, not a placeholder)"
    ]
  }
}
```

---

## What comes next (LLM-as-judge)

Rule-based checks can't answer: "Is this problem statement coherent?" or "Does the
solution actually address the problem?". That requires judgment. When you're ready
to add LLM-as-judge:

1. Add a `SemanticEvaluator` that makes a single LLM call with all 4 extracted
   fields and asks for a coherence score.
2. Add its result as a fifth metric to `AnalysisEvaluationReport`.
3. Weight it differently in the overall score (semantic checks are more expensive
   and less reliable than rule-based ones).

Keep rule-based checks running regardless — they're free and catch structural failures
that LLM judges often miss.
