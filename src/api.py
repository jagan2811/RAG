"""REST API for the RAG system.

    python -m src.api          # serves on API_HOST:API_PORT (default 127.0.0.1:8080)
    Interactive docs:          http://127.0.0.1:8080/docs

Auth: every endpoint except /health needs an API key, sent as
`Authorization: Bearer <key>` or `X-API-Key: <key>`. Configure keys in .env:
    API_KEYS=alice:<random key>,frontend:<random key>
    ADMIN_API_KEYS=ops:<random key>        # can also upload documents / run ingestion
Generate a key with:  python -c "import secrets; print(secrets.token_urlsafe(32))"

Endpoints:
    GET  /health                  liveness + chunk count (no auth)
    POST /search                  retrieved chunks only (no Claude call)
    POST /ask                     cited answer; "stream": true for server-sent events
    POST /feedback                thumbs up/down on an answer (by query_id)
    GET  /documents               ingested files and chunk counts
    POST /documents   (admin)     upload PDF/TXT/MD files and ingest them
    POST /ingest      (admin)     re-scan data/raw and ingest changes
"""

import hmac
import io
import json
import queue
import sys
import threading
from collections import Counter
from contextlib import asynccontextmanager, redirect_stdout
from pathlib import Path
from typing import Literal

import anthropic
from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .config import settings
from .ingest import run_ingest
from .loaders import SUPPORTED_EXTENSIONS
from .querylog import set_feedback
from .retrieve import Hit, retrieve
from .service import ask_question
from .vectorstore import get_collection

MAX_UPLOAD_MB = 50
_ingest_lock = threading.Lock()


# ---------- auth ----------

def _parse_keys(raw: str) -> dict[str, str]:
    """'name:key,name2:key2' -> {key: name}. A bare key gets a generic name."""
    keys = {}
    for i, item in enumerate(p.strip() for p in raw.split(",") if p.strip()):
        name, _, key = item.rpartition(":")
        keys[key] = name or f"key{i + 1}"
    return keys


USER_KEYS = _parse_keys(settings.api_keys)
ADMIN_KEYS = _parse_keys(settings.admin_api_keys)


def _lookup(presented: str, keys: dict[str, str]) -> str | None:
    # Constant-time comparison against every key, so timing doesn't leak which prefix matched.
    found = None
    for key, name in keys.items():
        if hmac.compare_digest(presented.encode(), key.encode()):
            found = name
    return found


def _presented_key(request: Request) -> str:
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return request.headers.get("x-api-key", "").strip()


def require_user(request: Request) -> str:
    key = _presented_key(request)
    name = key and (_lookup(key, ADMIN_KEYS) or _lookup(key, USER_KEYS))
    if not name:
        raise HTTPException(401, "Missing or invalid API key", headers={"WWW-Authenticate": "Bearer"})
    return name


def require_admin(request: Request) -> str:
    key = _presented_key(request)
    name = key and _lookup(key, ADMIN_KEYS)
    if not name:
        raise HTTPException(403 if key else 401, "Admin API key required")
    return name


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if not USER_KEYS and not ADMIN_KEYS:
        raise RuntimeError("No API keys configured. Set API_KEYS (and optionally ADMIN_API_KEYS) in .env; "
                           "see the docstring in src/api.py.")
    weak = [n for k, n in {**USER_KEYS, **ADMIN_KEYS}.items() if len(k) < 24]
    if weak:
        print(f"WARNING: API keys shorter than 24 characters: {', '.join(weak)}", file=sys.stderr)
    yield


app = FastAPI(title="Document Q&A API", version="1.0", lifespan=lifespan)


# ---------- models ----------

class Turn(BaseModel):
    question: str = Field(max_length=2000)
    answer: str = Field(max_length=20000)


class SearchRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(None, ge=1, le=20)
    source: str | None = Field(None, description="only search this file (path relative to data/raw)")


class AskRequest(SearchRequest):
    history: list[Turn] = Field(default_factory=list, max_length=10,
                                description="earlier turns of this conversation, oldest first")
    effort: Literal["low", "medium", "high"] | None = None
    stream: bool = False


class FeedbackRequest(BaseModel):
    query_id: str = Field(min_length=1, max_length=64)
    rating: Literal[1, -1]
    comment: str | None = Field(None, max_length=1000)


def hit_json(n: int, h: Hit) -> dict:
    return {"n": n, "location": h.location, "source": h.source, "page_start": h.page_start,
            "page_end": h.page_end, "section": h.section, "score": round(h.score, 4),
            "score_kind": h.score_kind, "text": h.text}


def _api_error(exc: Exception) -> HTTPException:
    if isinstance(exc, SystemExit):  # e.g. empty vector DB
        return HTTPException(503, str(exc))
    if isinstance(exc, anthropic.AuthenticationError):
        return HTTPException(500, "The server's Claude API key is invalid or missing")
    if isinstance(exc, TypeError) and ("api_key" in str(exc) or "authentication" in str(exc).lower()):
        # the SDK raises TypeError when it finds no credentials at all
        return HTTPException(500, "The server has no Claude API key configured (set ANTHROPIC_API_KEY)")
    if isinstance(exc, anthropic.RateLimitError):
        return HTTPException(429, "Claude API rate limit reached; retry shortly")
    if isinstance(exc, anthropic.APIStatusError):
        return HTTPException(502, f"Claude API error {exc.status_code}")
    if isinstance(exc, anthropic.APIConnectionError):
        return HTTPException(502, "Could not reach the Claude API")
    return HTTPException(500, f"Internal error: {type(exc).__name__}")


# ---------- endpoints ----------

@app.get("/health")
def health() -> dict:
    try:
        chunks = get_collection().count()
    except Exception as exc:  # report, don't crash, so orchestrators see the failure
        return {"status": "error", "error": type(exc).__name__}
    return {"status": "ok", "chunks": chunks, "llm_model": settings.llm_model,
            "retrieval": f"{settings.retrieval_mode}{' + rerank' if settings.rerank_model else ''}"}


@app.post("/search")
def search(req: SearchRequest, user: str = Depends(require_user)) -> dict:
    try:
        hits = retrieve(req.question, top_k=req.top_k, source=req.source)
    except SystemExit as exc:
        raise _api_error(exc)
    return {"hits": [hit_json(n, h) for n, h in enumerate(hits, 1)]}


@app.post("/ask")
def ask(req: AskRequest, user: str = Depends(require_user)):
    history = [(t.question, t.answer) for t in req.history]
    kwargs = dict(channel="api", user=user, history=history, top_k=req.top_k, source=req.source, effort=req.effort)

    if not req.stream:
        try:
            res = ask_question(req.question, **kwargs)
        except (Exception, SystemExit) as exc:
            raise _api_error(exc)
        return _done_payload(res)

    # Server-sent events: "retrieved" (chunks), many "text" deltas, then "done" or "error".
    events: queue.Queue = queue.Queue()

    def worker():
        try:
            res = ask_question(
                req.question, **kwargs,
                on_hits=lambda hits, q: events.put(("retrieved", {
                    "search_query": q, "hits": [hit_json(n, h) for n, h in enumerate(hits, 1)]})),
                on_text=lambda s: events.put(("text", {"text": s})),
            )
            events.put(("done", _done_payload(res, include_hits=False)))
        except (Exception, SystemExit) as exc:
            err = _api_error(exc)
            events.put(("error", {"status": err.status_code, "detail": err.detail}))
        finally:
            events.put(None)

    threading.Thread(target=worker, daemon=True).start()

    def stream():
        while (item := events.get()) is not None:
            name, data = item
            yield f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def _done_payload(res, include_hits: bool = True) -> dict:
    a = res.answer
    payload = {
        "query_id": res.query_id,
        "answer": a.text,
        "cited": a.cited,  # [n] markers in the answer refer to hits[n-1]
        "search_query": res.search_query,
        "stop_reason": a.stop_reason,
        "model": a.model or None,
        "usage": {"input_tokens": a.input_tokens, "output_tokens": a.output_tokens},
        "cost_usd": round(res.cost_usd, 6) if res.cost_usd is not None else None,
        "latency_ms": {"retrieval": res.retrieval_ms, "total": res.total_ms},
    }
    if include_hits:
        payload["hits"] = [hit_json(n, h) for n, h in enumerate(a.hits, 1)]
    return payload


@app.post("/feedback")
def feedback(req: FeedbackRequest, user: str = Depends(require_user)) -> dict:
    if not settings.log_queries:
        raise HTTPException(409, "Query logging is disabled (LOG_QUERIES=false)")
    if not set_feedback(req.query_id, req.rating, req.comment):
        raise HTTPException(404, "Unknown query_id")
    return {"ok": True}


@app.get("/documents")
def documents(user: str = Depends(require_user)) -> dict:
    metas = get_collection().get(include=["metadatas"])["metadatas"]
    counts = Counter(m["source"] for m in metas)
    return {"documents": [{"source": s, "chunks": n} for s, n in sorted(counts.items())],
            "total_chunks": len(metas)}


def _run_ingest_captured() -> str:
    log = io.StringIO()
    with _ingest_lock, redirect_stdout(log):
        try:
            run_ingest(rebuild=False)
        except SystemExit as exc:
            print(exc)
    return log.getvalue().strip()


@app.post("/documents")
def upload_documents(files: list[UploadFile] = File(...), admin: str = Depends(require_admin)) -> dict:
    allowed = sorted(SUPPORTED_EXTENSIONS)
    saved = []
    settings.raw_dir.mkdir(parents=True, exist_ok=True)
    for f in files:
        name = Path(f.filename or "").name  # drop any directory parts: no path traversal
        if not name or name.startswith(".") or Path(name).suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise HTTPException(400, f"{f.filename!r}: only {', '.join(allowed)} files are accepted")
        data = f.file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
        if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
            raise HTTPException(413, f"{name}: larger than {MAX_UPLOAD_MB} MB")
        (settings.raw_dir / name).write_bytes(data)
        saved.append(name)
    return {"saved": saved, "ingest_log": _run_ingest_captured()}


@app.post("/ingest")
def ingest(admin: str = Depends(require_admin)) -> dict:
    return {"ingest_log": _run_ingest_captured()}


def main() -> None:
    import uvicorn

    uvicorn.run(app, host=settings.api_host, port=settings.api_port)


if __name__ == "__main__":
    main()
