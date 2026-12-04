"""Central settings for the RAG pipeline. Override any value via .env."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    # Paths
    raw_dir: Path = Path(os.getenv("RAW_DIR", ROOT / "data" / "raw"))
    chroma_dir: Path = Path(os.getenv("CHROMA_DIR", ROOT / "data" / "chroma"))
    eval_dir: Path = Path(os.getenv("EVAL_DIR", ROOT / "eval"))
    collection_name: str = "documents"

    # Models
    llm_model: str = os.getenv("LLM_MODEL", "claude-opus-5-5")
    llm_effort: str = os.getenv("LLM_EFFORT", "medium")  # low | medium | high | xhigh | max
    llm_max_tokens: int = int(os.getenv("LLM_MAX_TOKENS", "64000"))  # a ceiling; you pay only for tokens used
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    judge_model: str = os.getenv("JUDGE_MODEL", "claude-haiku-5-5")  # grades answers in eval_answers

    # Chunking (in tokens, approximated)
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "500"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "75"))

    # Retrieval
    top_k: int = int(os.getenv("TOP_K", "5"))
    retrieval_mode: str = os.getenv("RETRIEVAL_MODE", "hybrid")  # vector | hybrid (vector + keyword)
    # Cross-encoder that re-orders candidates; empty = no reranking. ~1s/question on CPU.
    rerank_model: str = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    candidates: int = int(os.getenv("CANDIDATES", "20"))  # first-stage results to fuse / rerank

    # Follow-up questions in chat are rewritten into standalone search queries by this model.
    rewrite_model: str = os.getenv("REWRITE_MODEL", "claude-haiku-5-5")  # empty = off

    # Query log + feedback (SQLite). Questions may contain sensitive data.
    log_queries: bool = os.getenv("LOG_QUERIES", "true").lower() in ("1", "true", "yes", "on")
    log_db: Path = Path(os.getenv("LOG_DB", ROOT / "data" / "logs" / "queries.db"))

    # Chroma server (Docker). Empty = local files in chroma_dir.
    chroma_host: str = os.getenv("CHROMA_HOST", "")
    chroma_port: int = int(os.getenv("CHROMA_PORT", "8000"))

    # REST API
    api_host: str = os.getenv("API_HOST", "127.0.0.1")
    api_port: int = int(os.getenv("API_PORT", "8080"))
    # "name:key" pairs, comma-separated. Admin keys can also upload documents and run ingestion.
    api_keys: str = os.getenv("API_KEYS", "")
    admin_api_keys: str = os.getenv("ADMIN_API_KEYS", "")

    # Chat UI password; empty = no login (fine on localhost, not on a network).
    ui_password: str = os.getenv("UI_PASSWORD", "")

    # Secrets
    anthropic_api_key: str | None = os.getenv("ANTHROPIC_API_KEY") or None


settings = Settings()
