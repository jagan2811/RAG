"""Embedding model wrapper, shared by ingestion and retrieval."""

import os
from functools import lru_cache

# Windows without Developer Mode can't make symlinks; the HF cache still works, so hide the warning.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from sentence_transformers import SentenceTransformer

from .config import settings

# BGE models embed queries better with this instruction; documents get no prefix.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    return SentenceTransformer(settings.embedding_model, device="cpu")


def max_tokens() -> int:
    """Largest chunk the model can read (its limit minus the [CLS]/[SEP] tokens)."""
    return get_model().max_seq_length - 2


def count_tokens(text: str) -> int:
    return len(get_model().tokenizer(text, add_special_tokens=False)["input_ids"])


def split_by_tokens(text: str, size: int) -> list[str]:
    """Cut text into pieces of at most `size` tokens, keeping the original characters."""
    enc = get_model().tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    pieces = []
    for i in range(0, len(offsets), size):
        window = offsets[i : i + size]
        piece = text[window[0][0] : window[-1][1]].strip()
        if piece:
            pieces.append(piece)
    return pieces


def embed_documents(texts: list[str], show_progress: bool = False) -> list[list[float]]:
    vectors = get_model().encode(
        texts, batch_size=32, normalize_embeddings=True, show_progress_bar=show_progress
    )
    return vectors.tolist()


def embed_query(text: str) -> list[float]:
    prefix = BGE_QUERY_PREFIX if "bge" in settings.embedding_model.lower() else ""
    return get_model().encode(prefix + text, normalize_embeddings=True).tolist()
