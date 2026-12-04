"""Cross-encoder reranking.

The embedding model scores question and chunk separately (fast, approximate).
A cross-encoder reads the question and a chunk *together* and scores how well
the chunk answers it: much more accurate, but too slow to run over the whole
database, so it only re-orders the top candidates from the first-stage search.
"""

import os
from functools import lru_cache

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from sentence_transformers import CrossEncoder  # noqa: E402


@lru_cache(maxsize=2)
def _model(name: str) -> CrossEncoder:
    return CrossEncoder(name, device="cpu")


def rerank_scores(model_name: str, question: str, texts: list[str]) -> list[float]:
    if not texts:
        return []
    return [float(s) for s in _model(model_name).predict([(question, t) for t in texts], batch_size=16)]
