import re
from dataclasses import dataclass

from packages.rag.chunker import chunk_text
from packages.rag.embeddings import create_embeddings
from packages.rag.retriever import retrieve
from packages.rag.vector_store import InMemoryVectorStore

# One natural-language query per analysis category.
# These are embedded and compared against chunk embeddings to find
# the most relevant deck sections for each topic.
CATEGORY_QUERIES: dict[str, str] = {
    "company_overview": "company name industry sector stage",
    "problem": "problem pain point customer need market gap",
    "solution": "solution product features technology how it works",
    "business_model": "business model pricing revenue monetization how they make money",
    "traction": "traction users customers revenue growth metrics waitlist",
    "funding": "funding ask investment amount use of funds capital raise",
}


@dataclass
class DeckRAGContext:
    """
    The retrieved context for each analysis category.
    This is what gets sent to the LLM instead of the full raw deck text —
    smaller, cheaper, and grounded in the most relevant sections.
    """
    company_overview: str
    problem: str
    solution: str
    business_model: str
    traction: str
    funding: str


def build_deck_context(deck_text: str) -> DeckRAGContext:
    """
    Full RAG pipeline — converts raw deck text into per-category context.

    Steps:
    1. Clean the text (normalize whitespace)
    2. Chunk into overlapping segments
    3. Embed all chunks in one batched API call
    4. Store embeddings in memory
    5. For each category, retrieve the 3 most relevant chunks
    6. Return a DeckRAGContext with the joined chunk text per category
    """
    cleaned = _clean_text(deck_text)
    chunks = chunk_text(cleaned)

    # Batch all chunks into one embedding API call — cheaper than one per chunk
    chunk_texts = [c.text for c in chunks]
    embeddings = create_embeddings(chunk_texts)

    store = InMemoryVectorStore()
    store.add_chunks(chunks, embeddings)

    context_data = {
        category: _join_chunks(retrieve(query, store, top_k=3))
        for category, query in CATEGORY_QUERIES.items()
    }

    return DeckRAGContext(**context_data)


def _clean_text(text: str) -> str:
    """Collapse excessive whitespace so chunks don't waste tokens on blank lines."""
    text = re.sub(r"\n{3,}", "\n\n", text)  # 3+ newlines → 2
    text = re.sub(r" {2,}", " ", text)       # multiple spaces → 1
    return text.strip()


def _join_chunks(chunks) -> str:
    """Join retrieved chunk texts with a separator so the LLM sees clear boundaries."""
    return "\n---\n".join(c.text for c in chunks)
