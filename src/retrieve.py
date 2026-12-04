"""Find the chunks most relevant to a question.

    python -m src.retrieve "How many leave days do I get?"
    python -m src.retrieve "warranty period" --k 3 --source warranty.pdf

Pipeline (each stage configurable in .env, see config.py):
  1. vector search          top CANDIDATES chunks by embedding similarity
  2. + keyword search       if RETRIEVAL_MODE=hybrid: BM25 top CANDIDATES,
                            merged with the vector results by reciprocal rank fusion
  3. + rerank               if RERANK_MODEL is set: a cross-encoder re-scores the
                            merged candidates
  4. keep the top TOP_K
"""

import argparse
import sys
import threading
from dataclasses import dataclass

from . import keyword_search
from .config import settings
from .embeddings import embed_query
from .vectorstore import get_collection

RRF_K = 60  # standard reciprocal-rank-fusion constant
_lock = threading.Lock()  # the API serves requests on several threads; models and the BM25 index are shared


@dataclass
class Hit:
    id: str
    text: str
    source: str
    page_start: int | None
    page_end: int | None
    section: str
    score: float  # higher = more relevant; meaning depends on score_kind
    score_kind: str = "cosine"  # cosine (vector only) | rrf (hybrid) | rerank (cross-encoder)

    @property
    def location(self) -> str:
        """Human-readable citation, e.g. 'warranty.pdf, p.3' or 'handbook.md › Leave Policy'."""
        if self.page_start is None:
            return f"{self.source} › {self.section}" if self.section else self.source
        pages = f"p.{self.page_start}" if self.page_start == self.page_end else f"pp.{self.page_start}-{self.page_end}"
        return f"{self.source}, {pages}"

    def covers(self, source: str, page: int | None = None, text: str | None = None) -> bool:
        """True if this hit comes from `source`, and contains `page` and `text` when given.

        `text` is matched case-insensitively with whitespace collapsed, so line
        breaks in the chunk don't cause false misses.
        """
        if self.source != source:
            return False
        if page is not None and self.page_start is not None and not (self.page_start <= page <= self.page_end):
            return False
        if text and _norm(text) not in _norm(self.text):
            return False
        return True


def _norm(s: str) -> str:
    return " ".join(s.lower().split())


Candidate = tuple[str, str, dict, float]  # (id, text, metadata, score)


def _vector_search(question: str, n: int, source: str | None) -> list[Candidate]:
    collection = get_collection()
    result = collection.query(
        query_embeddings=[embed_query(question)],
        n_results=min(n, collection.count()),
        where={"source": source} if source else None,
        include=["documents", "metadatas", "distances"],
    )
    return [
        (cid, doc, meta, 1.0 - dist)  # Chroma returns cosine distance
        for cid, doc, meta, dist in zip(
            result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
        )
    ]


def _fuse(*rankings: list[Candidate]) -> list[Candidate]:
    """Reciprocal rank fusion: rewards chunks ranked well by either search, without mixing raw scores."""
    fused: dict[str, list] = {}
    for ranking in rankings:
        for rank, (cid, doc, meta, _score) in enumerate(ranking, 1):
            entry = fused.setdefault(cid, [cid, doc, meta, 0.0])
            entry[3] += 1.0 / (RRF_K + rank)
    return sorted((tuple(e) for e in fused.values()), key=lambda c: c[3], reverse=True)


def retrieve(
    question: str,
    top_k: int | None = None,
    source: str | None = None,
    mode: str | None = None,
    rerank_model: str | None = None,
) -> list[Hit]:
    """Return the top_k chunks for `question`. `mode` / `rerank_model` override .env
    (pass rerank_model="" to turn reranking off)."""
    with _lock:
        return _retrieve(question, top_k, source, mode, rerank_model)


def _retrieve(question, top_k, source, mode, rerank_model) -> list[Hit]:
    if get_collection().count() == 0:
        raise SystemExit("The vector DB is empty. Run: python -m src.ingest")
    k = top_k or settings.top_k
    mode = mode or settings.retrieval_mode
    rerank_model = settings.rerank_model if rerank_model is None else rerank_model
    if mode not in ("vector", "hybrid"):
        raise SystemExit(f"Unknown RETRIEVAL_MODE {mode!r}: use vector or hybrid")
    n = max(settings.candidates, k)

    candidates = _vector_search(question, n, source)
    kind = "cosine"
    if mode == "hybrid":
        candidates = _fuse(candidates, keyword_search.search(question, n, source))[:n]
        kind = "rrf"
    if rerank_model:
        from .reranker import rerank_scores  # imported lazily: loads a second model

        scores = rerank_scores(rerank_model, question, [c[1] for c in candidates])
        candidates = sorted(
            ((c[0], c[1], c[2], s) for c, s in zip(candidates, scores)), key=lambda c: c[3], reverse=True
        )
        kind = "rerank"

    return [
        Hit(
            id=cid,
            text=doc,
            source=meta["source"],
            page_start=meta.get("page_start"),
            page_end=meta.get("page_end"),
            section=meta.get("section", ""),
            score=score,
            score_kind=kind,
        )
        for cid, doc, meta, score in candidates[:k]
    ]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question")
    parser.add_argument("--k", type=int, default=settings.top_k, help="number of chunks to return")
    parser.add_argument("--source", help="only search this file")
    parser.add_argument("--full", action="store_true", help="print whole chunks, not previews")
    parser.add_argument("--mode", choices=["vector", "hybrid"], help="override RETRIEVAL_MODE")
    parser.add_argument("--rerank", metavar="MODEL", help="override RERANK_MODEL ('' = off)")
    args = parser.parse_args()

    hits = retrieve(args.question, top_k=args.k, source=args.source, mode=args.mode, rerank_model=args.rerank)
    for rank, h in enumerate(hits, 1):
        print(f"[{rank}] {h.score_kind} {h.score:.3f}  {h.location}  ({h.id})")
        body = h.text if args.full else h.text[:300].replace("\n", " ") + ("…" if len(h.text) > 300 else "")
        print(f"    {body}\n")


if __name__ == "__main__":
    main()
