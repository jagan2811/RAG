"""Chroma collection access, shared by ingestion and retrieval.

Two modes:
- local files in CHROMA_DIR (default): one process at a time, simplest;
- Chroma server at CHROMA_HOST:CHROMA_PORT (Docker): several processes (API
  and chat UI) can read and write safely at the same time.

The collection stores `ingest_version`, bumped after every ingestion that
changes anything, so in-memory caches (the BM25 index) know to rebuild.
"""

import chromadb

from .config import settings

try:
    from chromadb.errors import NotFoundError
except ImportError:  # older chromadb raised ValueError
    NotFoundError = ValueError


def _client():
    if settings.chroma_host:
        return chromadb.HttpClient(host=settings.chroma_host, port=settings.chroma_port)
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(settings.chroma_dir))


def get_collection(reset: bool = False):
    client = _client()

    if reset:
        try:
            client.delete_collection(settings.collection_name)
        except (NotFoundError, ValueError):
            pass  # didn't exist

    try:
        # get first: get_or_create could overwrite stored metadata (ingest_version) on some versions
        collection = client.get_collection(settings.collection_name, embedding_function=None)
    except (NotFoundError, ValueError):
        collection = client.create_collection(
            name=settings.collection_name,
            embedding_function=None,  # we always pass our own vectors
            configuration={"hnsw": {"space": "cosine"}},
            metadata={"embedding_model": settings.embedding_model, "ingest_version": 0},
        )

    stored_model = (collection.metadata or {}).get("embedding_model")
    if stored_model and stored_model != settings.embedding_model:
        raise SystemExit(
            f"The vector DB was built with '{stored_model}' but config says "
            f"'{settings.embedding_model}'. Vectors from different models can't be mixed. "
            f"Run: python -m src.ingest --rebuild"
        )
    return collection


def ingest_version(collection) -> int:
    return int((collection.metadata or {}).get("ingest_version", 0))


def bump_ingest_version(collection) -> None:
    meta = dict(collection.metadata or {})
    meta["ingest_version"] = ingest_version(collection) + 1
    meta.setdefault("embedding_model", settings.embedding_model)
    collection.modify(metadata=meta)
