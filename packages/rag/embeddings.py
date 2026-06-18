import os

from openai import OpenAI

# Default to OpenAI's smallest, cheapest embedding model.
# Override by setting OPENAI_EMBEDDING_MODEL in your .env file.
_DEFAULT_MODEL = "text-embedding-3-small"


def _get_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY environment variable is not set. "
            "Copy .env.example to .env and add your key."
        )
    return OpenAI(api_key=api_key)


def _get_model() -> str:
    # Read from env at call time so tests can override it with monkeypatch
    return os.getenv("OPENAI_EMBEDDING_MODEL", _DEFAULT_MODEL)


def create_embedding(text: str) -> list[float]:
    """Return the embedding vector for a single string."""
    response = _get_client().embeddings.create(model=_get_model(), input=text)
    return response.data[0].embedding


def create_embeddings(texts: list[str]) -> list[list[float]]:
    """
    Return embedding vectors for a list of strings in one API call.

    Why batch instead of looping create_embedding()?
    One round-trip to the API instead of N. Cheaper and faster.
    OpenAI guarantees the response order matches the input order.
    """
    response = _get_client().embeddings.create(model=_get_model(), input=texts)
    return [item.embedding for item in response.data]
