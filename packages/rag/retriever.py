from packages.rag.embeddings import create_embedding
from packages.rag.vector_store import InMemoryVectorStore, RetrievedChunk


def retrieve(
    query: str,
    store: InMemoryVectorStore,
    top_k: int = 3,
) -> list[RetrievedChunk]:
    """
    Embed `query` and return the top_k most semantically similar chunks
    from `store`.

    The query is a short phrase describing what we're looking for, e.g.:
      "problem pain point customer need"

    OpenAI's embedding model places semantically related text near each other
    in vector space. So chunks about the problem will score higher against
    a "problem" query than chunks about funding — even if they share no
    exact keywords.
    """
    query_embedding = create_embedding(query)
    return store.similarity_search(query_embedding, top_k=top_k)
