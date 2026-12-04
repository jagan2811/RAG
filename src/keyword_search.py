"""BM25 keyword search over the chunks stored in Chroma.

Vector search matches meaning but can miss exact terms (product codes, names,
numbers like "10 business days"); keyword search catches those. retrieve()
combines both.

The index is built in memory from the Chroma collection on first use and
rebuilt automatically when the database file changes (after ingestion).
No extra dependency: BM25 is ~30 lines.
"""

import math
import re
from collections import Counter
from dataclasses import dataclass

from .config import settings
from .vectorstore import get_collection, ingest_version

STOPWORDS = set(
    "a an and are as at be but by can do does for from has have how i if in into is it its may me my "
    "no not of on or our so than that the their them then there these they this to was we what when "
    "where which who why will with you your".split()
)
K1, B = 1.5, 0.75


def _stem(word: str) -> str:
    """Very light stemming so plurals match: receipts -> receipt, policies -> policy."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


@dataclass
class _Index:
    key: tuple
    ids: list[str]
    docs: list[str]
    metas: list[dict]
    tfs: list[Counter]
    lengths: list[int]
    avg_len: float
    idf: dict[str, float]


_index: _Index | None = None


def _db_key(collection) -> tuple:
    # ingest_version changes on every ingestion that modifies data (works with a Chroma server too);
    # the local file's mtime is an extra guard for databases changed by older code.
    sqlite = settings.chroma_dir / "chroma.sqlite3"
    mtime = sqlite.stat().st_mtime_ns if not settings.chroma_host and sqlite.exists() else 0
    return (collection.count(), ingest_version(collection), mtime)


def _get_index() -> _Index:
    global _index
    collection = get_collection()
    key = _db_key(collection)
    if _index is None or _index.key != key:
        data = collection.get(include=["documents", "metadatas"])
        tfs = [Counter(tokenize(d)) for d in data["documents"]]
        lengths = [sum(tf.values()) for tf in tfs]
        n = len(tfs)
        df = Counter(term for tf in tfs for term in tf)
        _index = _Index(
            key=key, ids=data["ids"], docs=data["documents"], metas=data["metadatas"], tfs=tfs,
            lengths=lengths, avg_len=(sum(lengths) / n) if n else 0.0,
            idf={t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()},
        )
    return _index


def search(query: str, top_n: int, source: str | None = None) -> list[tuple[str, str, dict, float]]:
    """Return [(id, text, metadata, bm25_score)] best first; only chunks sharing a term with the query."""
    idx = _get_index()
    terms = tokenize(query)
    scored = []
    for i, tf in enumerate(idx.tfs):
        if source and idx.metas[i]["source"] != source:
            continue
        s = 0.0
        for t in terms:
            f = tf.get(t)
            if f:
                s += idx.idf[t] * f * (K1 + 1) / (f + K1 * (1 - B + B * idx.lengths[i] / idx.avg_len))
        if s > 0:
            scored.append((s, i))
    scored.sort(reverse=True)
    return [(idx.ids[i], idx.docs[i], idx.metas[i], s) for s, i in scored[:top_n]]
