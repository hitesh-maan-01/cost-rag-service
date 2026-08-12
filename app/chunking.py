import hashlib
import tiktoken
from app.config import settings

_encoder = tiktoken.get_encoding("cl100k_base")


def chunk_text(text: str, chunk_size: int = None, overlap: int = None) -> list[str]:
    """Token-based sliding-window chunking."""
    chunk_size = chunk_size or settings.CHUNK_SIZE
    overlap = overlap or settings.CHUNK_OVERLAP

    tokens = _encoder.encode(text)
    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunk_tokens = tokens[start:end]
        chunks.append(_encoder.decode(chunk_tokens))
        if end == len(tokens):
            break
        start += chunk_size - overlap
    return chunks


def make_point_id(source_path: str, chunk_index: int, chunk_text_content: str) -> str:
    """Deterministic ID -> enables idempotent re-ingest (same input = same ID = upsert overwrite)."""
    raw = f"{source_path}|{chunk_index}|{chunk_text_content}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()