"""The full question-answering flow, shared by the API, chat UI and CLI.

rewrite follow-up → retrieve → answer with Claude → log

Keeping it in one place means every channel gets the same behaviour and the
same logging. (The eval runners call retrieve()/answer() directly and are not
logged.)
"""

import time
from dataclasses import dataclass
from typing import Callable

from .generate import Answer, answer
from .pricing import cost_usd
from .querylog import log_query
from .retrieve import Hit, retrieve
from .rewrite import rewrite_query


@dataclass
class AskResult:
    answer: Answer
    query_id: str
    search_query: str  # what retrieval searched for (rewritten follow-up, or the question)
    hits: list[Hit]
    retrieval_ms: int
    total_ms: int
    cost_usd: float | None


def _status(a: Answer) -> str:
    if not a.hits:
        return "no_hits"
    return {"refusal": "refusal", "max_tokens": "truncated"}.get(a.stop_reason or "", "ok")


def ask_question(
    question: str,
    *,
    channel: str,
    history: list[tuple[str, str]] | None = None,
    top_k: int | None = None,
    source: str | None = None,
    effort: str | None = None,
    user: str | None = None,
    on_text: Callable[[str], None] | None = None,
    on_status: Callable[[str], None] | None = None,
    on_hits: Callable[[list[Hit], str], None] | None = None,
    client=None,
) -> AskResult:
    status = on_status or (lambda _s: None)
    started = time.perf_counter()
    search_query, hits, retrieval_ms = question, [], None
    try:
        if history:
            status("Understanding follow-up…")
            search_query = rewrite_query(question, history, client=client)
        status("Searching…")
        t = time.perf_counter()
        hits = retrieve(search_query, top_k=top_k, source=source)
        retrieval_ms = int((time.perf_counter() - t) * 1000)
        if on_hits:
            on_hits(hits, search_query)
        status("Writing answer…")
        result = answer(question, hits=hits, on_text=on_text, client=client, history=history, effort=effort)
    except Exception as exc:
        log_query(channel=channel, user=user, question=question,
                  search_query=search_query if search_query != question else None,
                  retrieved=[h.location for h in hits], retrieval_ms=retrieval_ms,
                  total_ms=int((time.perf_counter() - started) * 1000),
                  status="error", error=f"{type(exc).__name__}: {exc}"[:500])
        raise

    total_ms = int((time.perf_counter() - started) * 1000)
    cost = cost_usd(result.model, result.input_tokens, result.output_tokens) if result.model else 0.0
    query_id = log_query(
        channel=channel, user=user, question=question,
        search_query=search_query if search_query != question else None,
        answer=result.text, cited=[h.location for _, h in result.sources],
        retrieved=[h.location for h in hits], model=result.model or None,
        input_tokens=result.input_tokens, output_tokens=result.output_tokens, cost_usd=cost,
        retrieval_ms=retrieval_ms, total_ms=total_ms, status=_status(result),
    )
    return AskResult(result, query_id, search_query, hits, retrieval_ms, total_ms, cost)
