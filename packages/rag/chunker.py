import uuid

from pydantic import BaseModel


class TextChunk(BaseModel):
    """A slice of the original deck text, ready to be embedded."""
    chunk_id: str
    text: str
    start_index: int  # character position where this chunk starts in the original text
    end_index: int    # character position where it ends


def chunk_text(
    text: str,
    chunk_size: int = 800,
    overlap: int = 150,
) -> list[TextChunk]:
    """
    Split `text` into overlapping chunks of `chunk_size` characters.

    Why overlap?
    Ideas in a pitch deck don't always fit neatly inside one chunk.
    A key sentence might fall right at the boundary between two chunks.
    Overlapping by `overlap` characters ensures boundary content appears
    fully in at least one chunk and won't be missed during retrieval.

    Example (chunk_size=10, overlap=3, step=7):
      text     = "ABCDEFGHIJKLMNOP"
      chunk 0  = "ABCDEFGHIJ"   (0 → 10)
      chunk 1  = "HIJKLMNOP..."  (7 → 17)  ← overlaps "HIJ" with chunk 0
    """
    if not text:
        return []

    step = chunk_size - overlap  # how far to advance the window each iteration
    chunks: list[TextChunk] = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(
            TextChunk(
                chunk_id=str(uuid.uuid4()),
                text=text[start:end],
                start_index=start,
                end_index=end,
            )
        )
        if end == len(text):
            break
        start += step

    return chunks
