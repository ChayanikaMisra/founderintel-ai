import math
from dataclasses import dataclass

from pydantic import BaseModel

from packages.rag.chunker import TextChunk


class RetrievedChunk(BaseModel):
    """A chunk returned by a similarity search, with its relevance score."""
    chunk_id: str
    text: str
    score: float  # cosine similarity — 1.0 = identical direction, 0.0 = unrelated


@dataclass
class _StoredEntry:
    """Internal pairing of a TextChunk with its embedding vector."""
    chunk: TextChunk
    embedding: list[float]


class InMemoryVectorStore:
    """
    A simple vector store backed by a plain Python list.

    Why start here instead of Qdrant or Pinecone?
    No Docker, no accounts, no network calls — just Python.
    For Step 5 this is the right tradeoff: we learn the concepts without
    infrastructure overhead. When we need persistence or scale, we can
    swap this class for a real vector DB without changing anything else.
    """

    def __init__(self) -> None:
        self._entries: list[_StoredEntry] = []

    def add_chunks(
        self, chunks: list[TextChunk], embeddings: list[list[float]]
    ) -> None:
        """Store chunks paired with their embedding vectors."""
        for chunk, embedding in zip(chunks, embeddings):
            self._entries.append(_StoredEntry(chunk=chunk, embedding=embedding))

    def similarity_search(
        self, query_embedding: list[float], top_k: int = 5
    ) -> list[RetrievedChunk]:
        """
        Score every stored chunk against the query using cosine similarity,
        then return the top_k highest-scoring chunks.
        """
        scored = [
            RetrievedChunk(
                chunk_id=entry.chunk.chunk_id,
                text=entry.chunk.text,
                score=_cosine_similarity(query_embedding, entry.embedding),
            )
            for entry in self._entries
        ]
        scored.sort(key=lambda c: c.score, reverse=True)
        return scored[:top_k]


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """
    Cosine similarity measures the angle between two vectors.
      score ≈  1.0 → vectors point the same direction (very relevant)
      score ≈  0.0 → vectors are perpendicular (unrelated)
      score ≈ -1.0 → vectors point opposite directions (very different)

    We use cosine rather than Euclidean distance because embedding magnitudes
    vary — cosine focuses on direction, which is what matters for meaning.
    """
    dot = sum(x * y for x, y in zip(a, b))
    mag_a = math.sqrt(sum(x * x for x in a))
    mag_b = math.sqrt(sum(x * x for x in b))
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return dot / (mag_a * mag_b)
