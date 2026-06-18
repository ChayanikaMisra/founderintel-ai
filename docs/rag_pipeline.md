# RAG Pipeline

## Why we added RAG

Before Step 5, `analyze_deck` sent the entire raw deck text to the LLM in one message.
This works for short decks but has real problems at scale:

- **Cost.** Every token you send to the LLM costs money. A 40-page deck can be 20,000+ tokens.
- **Context window limits.** LLMs have a maximum input size. Long decks can exceed it.
- **Hallucination.** The longer and noisier the input, the more likely the LLM is to
  fabricate details or blend information from unrelated sections.

RAG (Retrieval-Augmented Generation) solves this by finding and sending only the
*most relevant* sections of the deck for each question.

---

## How the pipeline works

```
Raw deck text
  │
  ▼
1. CLEAN
   Normalize whitespace so chunks aren't wasted on blank lines.
   (packages/rag/rag_pipeline.py → _clean_text)

  │
  ▼
2. CHUNK
   Split into overlapping segments of ~800 characters.
   Overlap (150 chars) ensures ideas near chunk boundaries aren't cut off.
   (packages/rag/chunker.py → chunk_text)

  │
  ▼
3. EMBED  [one OpenAI API call for all chunks]
   Convert each chunk to a vector of 1536 floating-point numbers.
   Semantically similar text → vectors pointing in similar directions.
   (packages/rag/embeddings.py → create_embeddings)

  │
  ▼
4. STORE
   Save (chunk, embedding) pairs in an in-memory list.
   (packages/rag/vector_store.py → InMemoryVectorStore)

  │
  ▼
5. RETRIEVE  [6 separate queries, one per analysis category]
   For each category (problem, solution, traction, etc.) embed a short
   query phrase and find the 3 chunks with the highest cosine similarity.
   (packages/rag/retriever.py → retrieve)

  │
  ▼
6. ANALYZE
   Send only the retrieved context — not the full deck — to gpt-4o-mini.
   The LLM fills in each field with value + evidence from the context.
   (packages/services/deck_analysis_service.py → analyze_deck)
```

---

## Why in-memory instead of Qdrant / Pinecone?

External vector databases are great for production but add real complexity:
- Docker containers to run locally
- Accounts and API keys to set up
- Network calls that can fail

For Step 5 we only need to search across ~20 chunks (one deck). A plain Python
list with cosine similarity math handles this instantly. When we move to
persisting analyses in Step 6, we can swap `InMemoryVectorStore` for a real
vector DB without changing any other code — that's why the store is isolated
in its own class.

---

## What cosine similarity actually measures

An embedding is a list of numbers (a vector) representing the meaning of a piece of text.
The closer two vectors point in the same direction, the more semantically similar the text.

Cosine similarity measures that angle:
```
score = 1.0   → identical meaning
score = 0.0   → completely unrelated
score = -1.0  → opposite meaning
```

We don't care about vector *length* (how strongly a concept is expressed) — only
*direction* (what concept it expresses). That's why cosine similarity, not Euclidean distance.

---

## Current limitations

| Limitation | Impact | Future fix |
|-----------|--------|------------|
| In-memory store resets per request | Cannot reuse embeddings across calls | Add Qdrant or Postgres pgvector in Step 6 |
| One embedding API call per request | Extra latency and cost | Cache embeddings by deck hash |
| Character-based chunking | May cut sentences mid-way | Sentence or paragraph-aware chunking |
| top_k=3 fixed | May miss relevant context in very long decks | Adaptive k based on deck length |
| No re-ranking | Cosine similarity alone can miss nuance | Add cross-encoder re-ranking |

---

## What Step 6 should improve

1. **Persist analyses** — store results in PostgreSQL so users can retrieve history.
2. **Cache embeddings** — hash the deck text, skip re-embedding if already processed.
3. **Move to Qdrant** — replace `InMemoryVectorStore` with a persistent vector DB.
