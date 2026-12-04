"""Answer a question from retrieved chunks with Claude, with citations.

Each retrieved chunk is sent as its own `document` block with citations
enabled, so Claude's citations point at exact chunks (document_index = hit
position) instead of being free-text references we'd have to parse.

The answer streams: `on_text` is called with each piece of text as it
arrives, and citation markers like [1][3] are emitted at the end of each
cited passage.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import anthropic

from .config import settings
from .retrieve import Hit, retrieve

SYSTEM_PROMPT = """You answer questions using only the documents provided in the user's message. \
Each document is one excerpt from the user's files, titled with its location.

- Base every statement on the documents and cite them. Do not use outside knowledge.
- If the documents don't contain the answer, say so plainly in one sentence. \
Don't guess, and don't fill gaps with general knowledge.
- If the documents only partly answer the question, give what they support and say what's missing.
- If documents disagree, point out the disagreement and cite both.
- Be concise: lead with the direct answer, then any necessary detail. \
Don't mention "the documents" or "the excerpts" more than needed."""

NO_ANSWER = "I couldn't find anything relevant to that in the documents."


@dataclass
class Answer:
    text: str  # answer with [n] citation markers
    hits: list[Hit]  # everything sent to Claude, in order: [n] refers to hits[n-1]
    cited: list[int] = field(default_factory=list)  # 1-based indexes of hits actually cited
    stop_reason: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""

    @property
    def sources(self) -> list[tuple[int, Hit]]:
        return [(n, self.hits[n - 1]) for n in self.cited]


def build_documents(hits: list[Hit]) -> list[dict]:
    return [
        {
            "type": "document",
            "source": {"type": "text", "media_type": "text/plain", "data": h.text},
            "title": h.location,
            "citations": {"enabled": True},
        }
        for h in hits
    ]


def make_client() -> anthropic.Anthropic:
    # Uses ANTHROPIC_API_KEY from .env (loaded in config.py) or other SDK credentials.
    return anthropic.Anthropic()


def answer(
    question: str,
    hits: list[Hit] | None = None,
    on_text: Callable[[str], None] | None = None,
    client: anthropic.Anthropic | None = None,
    history: list[tuple[str, str]] | None = None,
    effort: str | None = None,
) -> Answer:
    """Answer `question` from `hits` (retrieved automatically if None).

    `history` is earlier (question, answer) pairs in this chat, oldest first.
    They're sent as plain text so Claude can follow up ("what about part-time
    staff?"); only the current turn carries documents.
    """
    if hits is None:
        hits = retrieve(question)
    emit = on_text or (lambda _s: None)

    if not hits:
        emit(NO_ANSWER)
        return Answer(text=NO_ANSWER, hits=[])

    client = client or make_client()
    parts: list[str] = []
    cited_order: list[int] = []
    block_type: str | None = None
    block_cites: list[int] = []

    def out(s: str) -> None:
        parts.append(s)
        emit(s)

    messages: list[dict] = []
    for past_q, past_a in history or []:
        messages.append({"role": "user", "content": past_q})
        messages.append({"role": "assistant", "content": past_a})
    messages.append(
        {"role": "user", "content": [*build_documents(hits), {"type": "text", "text": question}]}
    )

    with client.beta.messages.stream(
        model=settings.llm_model,
        max_tokens=settings.llm_max_tokens,
        system=SYSTEM_PROMPT,
        output_config={"effort": effort or settings.llm_effort},
        # If a safety classifier declines, the API retries on a fallback model in the same call.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        messages=messages,
    ) as stream:
        for event in stream:
            if event.type == "content_block_start":
                block_type = event.content_block.type
                block_cites = []
            elif event.type == "content_block_delta" and block_type == "text":
                if event.delta.type == "text_delta":
                    out(event.delta.text)
                elif event.delta.type == "citations_delta":
                    n = event.delta.citation.document_index + 1
                    if n not in block_cites:
                        block_cites.append(n)
            elif event.type == "content_block_stop" and block_type == "text":
                if block_cites:
                    out("".join(f"[{n}]" for n in sorted(block_cites)))
                    cited_order += [n for n in block_cites if n not in cited_order]
                block_type = None
        final = stream.get_final_message()

    if final.stop_reason == "refusal":
        msg = "\n\n(The model declined to answer this request.)"
        out(msg)
    elif final.stop_reason == "max_tokens":
        out("\n\n(Answer cut off: reached the max_tokens limit.)")

    return Answer(
        text="".join(parts).strip(),
        hits=hits,
        cited=sorted(cited_order),
        stop_reason=final.stop_reason,
        input_tokens=final.usage.input_tokens,
        output_tokens=final.usage.output_tokens,
        model=final.model,
    )
