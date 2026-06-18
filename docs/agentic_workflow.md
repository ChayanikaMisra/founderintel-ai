# Agentic Workflow — Step 6

## What "agentic" means here

An agentic system is one where an AI orchestrates a sequence of actions, with each
step potentially informing the next. In Step 6 we use LangGraph to convert the single
LLM call from Step 5 into a structured pipeline where three separate LLM calls each
have a distinct focus — and a formatter step turns the results into the API response.

This is the *beginning* of agentic behavior, not the full picture. True agents can make
decisions about what to do next, call external tools, retry on failure, and operate
in loops. Step 6 is a linear pipeline — same nodes in the same order every time.
But the architecture is now ready to grow in those directions.

---

## Normal LLM call vs. graph workflow

**Before Step 6 (one LLM call):**
```
user request
    → build RAG context
    → one LLM call: "analyze this startup"
    → API response
```

**After Step 6 (graph workflow):**
```
user request
    → build_rag_context_node  (RAG pipeline)
    → company_analysis_node   (LLM call 1: what is this company?)
    → risk_analysis_node      (LLM call 2: what could go wrong?)
    → investor_memo_node      (LLM call 3: write a VC memo)
    → response_formatter_node (no LLM: convert state → API shape)
    → API response
```

Why is this better?
- Each LLM call has a narrower, more specific prompt — less cognitive load per call.
- Risk analysis uses a critical prompt ("be honest about what could go wrong")
  separate from company analysis (which is naturally positive-framing).
- The investor memo is synthesized *from* the previous two outputs, not from scratch.
- Every intermediate result lives in the graph state and can be logged, inspected, or
  returned in a richer API response later.

---

## What "state" means in LangGraph

State is the shared whiteboard that every node can read from and write to.

```python
class DeckAnalysisState(TypedDict):
    deck_text: str                         # set before graph starts
    rag_context: Optional[DeckRAGContext]  # set by build_rag_context_node
    company_analysis: Optional[...]        # set by company_analysis_node
    risk_analysis: Optional[...]           # set by risk_analysis_node
    investor_memo: Optional[...]           # set by investor_memo_node
    final_response: Optional[...]          # set by response_formatter_node
```

Each node function receives the full current state and returns a dict of the keys
it wants to update. LangGraph merges those updates before the next node runs.

```python
def risk_analysis_node(state: DeckAnalysisState) -> dict:
    # Can read anything from the previous nodes
    context = state["rag_context"]
    # Returns only what it updates
    return {"risk_analysis": result}
```

This is why `investor_memo_node` can read both `company_analysis` AND `risk_analysis`
from state without either being passed to it explicitly — LangGraph has already merged
both into the state by the time that node runs.

---

## Why keep it linear first

Conditional routing, loops, and parallel branches in LangGraph are powerful but add
complexity. Before adding them, you should understand what each node does, how the
state flows, and where things can fail. A linear graph is:

- Easy to reason about (fixed execution order)
- Easy to test (each node is just a function)
- Easy to debug (add a log after any node to see the state)
- A solid foundation to extend

---

## What future steps can add

| Feature | What it means |
|---------|---------------|
| Conditional routing | If traction data is missing, re-retrieve more chunks and retry analysis |
| Web search tool | Allow a node to call a search API to find news about the company |
| Valuation agent | A separate node that estimates valuation based on traction + comparables |
| Evaluator agent | A node that checks the quality of previous nodes and loops back if poor |
| Retries | If an LLM call fails, retry with exponential backoff before giving up |
| Observability | Log every node's input/output to LangSmith for debugging |
| Memory | Allow the graph to remember previous analyses across sessions |
| Parallel nodes | Run company_analysis and risk_analysis in parallel to save time |
