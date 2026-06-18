"""
Tests for the RAG pipeline components.

These tests use simple hand-crafted vectors (e.g. [1.0, 0.0, 0.0]) to verify
cosine similarity logic without needing real OpenAI embeddings. OpenAI calls
are mocked wherever they would otherwise be needed.
"""
from unittest.mock import patch

from packages.rag.chunker import TextChunk, chunk_text
from packages.rag.rag_pipeline import CATEGORY_QUERIES, DeckRAGContext, build_deck_context
from packages.rag.retriever import retrieve
from packages.rag.vector_store import InMemoryVectorStore, RetrievedChunk


# ── chunker ───────────────────────────────────────────────────────────────────

def test_chunk_text_produces_multiple_chunks():
    text = "A" * 2000  # longer than one chunk
    chunks = chunk_text(text, chunk_size=800, overlap=150)
    assert len(chunks) > 1
    assert all(isinstance(c, TextChunk) for c in chunks)


def test_chunk_text_chunks_overlap():
    """
    With chunk_size=800 and overlap=150, each chunk's start should be
    before the previous chunk's end — that's what overlap means.
    """
    text = "A" * 2000
    chunks = chunk_text(text, chunk_size=800, overlap=150)
    for i in range(1, len(chunks)):
        assert chunks[i].start_index < chunks[i - 1].end_index, (
            f"Chunk {i} does not overlap with chunk {i - 1}"
        )


def test_chunk_text_short_input_produces_one_chunk():
    """Text shorter than chunk_size should produce exactly one chunk."""
    text = "Short pitch deck"
    chunks = chunk_text(text, chunk_size=800, overlap=150)
    assert len(chunks) == 1
    assert chunks[0].text == text


def test_chunk_text_covers_entire_text():
    """First chunk starts at 0; last chunk ends at len(text)."""
    text = "Hello World"
    chunks = chunk_text(text, chunk_size=5, overlap=2)
    assert chunks[0].start_index == 0
    assert chunks[-1].end_index == len(text)


def test_chunk_text_empty_string_returns_empty_list():
    assert chunk_text("") == []


# ── vector store ──────────────────────────────────────────────────────────────

def test_vector_store_returns_most_similar_chunk():
    """
    We use simple 3-D unit vectors to make similarity scores predictable:
      chunk_a embedding = [1, 0, 0] — same direction as query → score ≈ 1.0
      chunk_b embedding = [0, 1, 0] — perpendicular to query   → score ≈ 0.0

    This tests the cosine similarity math without any OpenAI calls.
    """
    store = InMemoryVectorStore()

    chunk_a = TextChunk(chunk_id="a", text="highly relevant text", start_index=0, end_index=20)
    chunk_b = TextChunk(chunk_id="b", text="completely unrelated", start_index=21, end_index=41)

    store.add_chunks(
        [chunk_a, chunk_b],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    )

    results = store.similarity_search(query_embedding=[1.0, 0.0, 0.0], top_k=2)

    assert results[0].chunk_id == "a"              # most similar should come first
    assert results[0].score > results[1].score     # score ordering is correct
    assert results[0].score > 0.99                 # [1,0,0]·[1,0,0] = 1.0


def test_vector_store_top_k_limits_results():
    """Requesting top_k=2 from 5 chunks should return exactly 2."""
    store = InMemoryVectorStore()
    chunks = [
        TextChunk(chunk_id=str(i), text=f"chunk {i}", start_index=i * 10, end_index=i * 10 + 10)
        for i in range(5)
    ]
    # Embeddings with decreasing similarity to query [1, 0]
    embeddings = [[1.0, 0.0], [0.9, 0.1], [0.7, 0.3], [0.5, 0.5], [0.1, 0.9]]
    store.add_chunks(chunks, embeddings)

    results = store.similarity_search([1.0, 0.0], top_k=2)
    assert len(results) == 2
    assert results[0].chunk_id == "0"  # highest similarity to [1, 0]


def test_vector_store_scores_are_sorted_descending():
    store = InMemoryVectorStore()
    chunks = [
        TextChunk(chunk_id="x", text="x", start_index=0, end_index=1),
        TextChunk(chunk_id="y", text="y", start_index=1, end_index=2),
    ]
    store.add_chunks(chunks, [[0.5, 0.5], [1.0, 0.0]])
    results = store.similarity_search([1.0, 0.0], top_k=2)
    assert results[0].score >= results[1].score


# ── retriever ─────────────────────────────────────────────────────────────────

def test_retriever_embeds_query_and_returns_chunks(monkeypatch):
    """
    Mock create_embedding so the retriever doesn't call OpenAI.
    Verify it passes the embedding to the store and returns results.
    """
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    store = InMemoryVectorStore()
    chunk = TextChunk(chunk_id="c1", text="relevant chunk", start_index=0, end_index=14)
    store.add_chunks([chunk], [[1.0, 0.0]])

    with patch("packages.rag.retriever.create_embedding", return_value=[1.0, 0.0]):
        results = retrieve("any query", store, top_k=1)

    assert len(results) == 1
    assert results[0].chunk_id == "c1"
    assert isinstance(results[0], RetrievedChunk)


def test_retriever_respects_top_k(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    store = InMemoryVectorStore()
    for i in range(5):
        chunk = TextChunk(chunk_id=str(i), text=f"chunk {i}", start_index=i, end_index=i + 1)
        store.add_chunks([chunk], [[1.0, float(i) * 0.1]])

    with patch("packages.rag.retriever.create_embedding", return_value=[1.0, 0.0]):
        results = retrieve("query", store, top_k=2)

    assert len(results) == 2


# ── rag_pipeline ──────────────────────────────────────────────────────────────

def test_build_deck_context_returns_all_categories(monkeypatch):
    """
    Mock create_embeddings (batch call) and retrieve (per-category call).
    Verify that build_deck_context returns a DeckRAGContext with all 6 categories
    populated, and that retrieve is called once per category.
    """
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    deck_text = "TechCorp is a fintech startup solving SMB payments. " * 30

    # A fake embedding vector: same for all chunks (math doesn't matter here)
    fake_embedding = [0.1] * 1536

    fake_retrieved = [RetrievedChunk(chunk_id="x", text="relevant context", score=0.9)]

    with patch(
        "packages.rag.rag_pipeline.create_embeddings",
        side_effect=lambda texts: [fake_embedding] * len(texts),
    ), patch(
        "packages.rag.rag_pipeline.retrieve",
        return_value=fake_retrieved,
    ) as mock_retrieve:
        context = build_deck_context(deck_text)

    assert isinstance(context, DeckRAGContext)

    # All six categories should be present and non-empty
    assert context.company_overview != ""
    assert context.problem != ""
    assert context.solution != ""
    assert context.business_model != ""
    assert context.traction != ""
    assert context.funding != ""

    # retrieve should be called once per category
    assert mock_retrieve.call_count == len(CATEGORY_QUERIES)
