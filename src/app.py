"""Streamlit chat UI for the RAG system.

    streamlit run src/app.py
"""

import io
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # streamlit runs this as a script

st.set_page_config(page_title="Document Q&A", page_icon="📄", layout="wide")

from src.config import settings  # noqa: E402  (light import; needed for the login gate)

if settings.ui_password and not st.session_state.get("authed"):
    import hmac

    st.markdown("### 📄 Document Q&A")
    pw = st.text_input("Password", type="password")
    if pw and hmac.compare_digest(pw.encode(), settings.ui_password.encode()):
        st.session_state.authed = True
        st.rerun()
    if pw:
        st.error("Wrong password")
    st.stop()

# PyTorch, sentence-transformers and the Anthropic SDK can take 30s+ to import on
# the first run after the server starts (later reruns reuse them), so show
# something instead of a blank page meanwhile.
_loading = st.empty()
if "src.generate" not in sys.modules:
    _loading.info("Loading models… the first start can take up to a minute.")

import anthropic  # noqa: E402

from src.config import settings  # noqa: E402
from src.ingest import run_ingest  # noqa: E402
from src.loaders import SUPPORTED_EXTENSIONS  # noqa: E402
from src.querylog import set_feedback  # noqa: E402
from src.retrieve import Hit, retrieve  # noqa: E402
from src.service import ask_question  # noqa: E402
from src.vectorstore import get_collection  # noqa: E402

_loading.empty()

HISTORY_TURNS = 3  # earlier Q&A pairs sent to Claude for follow-up questions


# ---------- helpers ----------

def md(text: str) -> str:
    """Escape $ so Streamlit doesn't render '$25 ... $40' as LaTeX."""
    return text.replace("$", r"\$")


def has_credentials() -> bool:
    return bool(settings.anthropic_api_key or os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"))


def db_summary() -> tuple[int, list[str]]:
    metas = get_collection().get(include=["metadatas"])["metadatas"]
    return len(metas), sorted({m["source"] for m in metas})


def hit_to_dict(h: Hit) -> dict:
    return {"location": h.location, "score": h.score, "score_kind": h.score_kind, "text": h.text}


def score_label(h: dict) -> str:
    return f"{h.get('score_kind', 'cosine')} score {h['score']:.3f}"


def render_sources(msg: dict) -> None:
    hits, cited = msg.get("hits", []), msg.get("cited", [])
    if cited:
        st.markdown("**Sources**")
        for n in cited:
            h = hits[n - 1]
            with st.expander(f"[{n}] {h['location']}"):
                st.caption(score_label(h))
                st.text(h["text"])
    uncited = [(n, h) for n, h in enumerate(hits, 1) if n not in cited]
    if uncited:
        label = "Retrieved chunks" if not cited else f"Other retrieved chunks ({len(uncited)}, not cited)"
        with st.expander(label, expanded=msg.get("retrieval_only", False)):
            for n, h in uncited:
                st.markdown(f"**[{n}] {h['location']}** · {score_label(h)}")
                st.text(h["text"])
                st.divider()
    if msg.get("search_query"):
        st.caption(f"Searched for: {md(msg['search_query'])}")
    if msg.get("meta"):
        st.caption(msg["meta"])
    render_feedback(msg)


def render_feedback(msg: dict) -> None:
    """Thumbs up/down under each answer, saved to the query log."""
    qid = msg.get("query_id")
    if not qid or not settings.log_queries:
        return
    value = st.feedback("thumbs", key=f"fb_{qid}")  # 1 = up, 0 = down, None = not rated
    if value is not None and msg.get("feedback") != value:
        set_feedback(qid, 1 if value == 1 else -1)
        msg["feedback"] = value


# ---------- sidebar ----------

with st.sidebar:
    st.header("📄 Document Q&A")

    chunk_count, sources = db_summary()
    st.caption(f"{chunk_count:,} chunks from {len(sources)} files · {settings.retrieval_mode} search"
               f"{' + rerank' if settings.rerank_model else ''}")

    credentials = has_credentials()
    if not credentials:
        st.warning("No ANTHROPIC_API_KEY in .env, so only retrieval works. Add a key and restart to get answers.")

    st.subheader("Settings")
    retrieval_only = st.toggle(
        "Retrieval only (don't call Claude)", value=not credentials, disabled=not credentials,
        help="Show which chunks would be sent, without generating an answer. Free; useful for debugging retrieval.",
    )
    top_k = st.slider("Chunks to retrieve", 1, 15, settings.top_k)
    source_filter = st.selectbox("Search in", ["All files", *sources])
    efforts = ["low", "medium", "high"]
    effort = st.select_slider(
        "Effort", efforts, value=settings.llm_effort if settings.llm_effort in efforts else "medium",
        help="Higher effort reasons more carefully but is slower and costs more.",
    )

    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.subheader("Add documents")
    uploads = st.file_uploader(
        "PDF, TXT or MD", type=[e.lstrip(".") for e in sorted(SUPPORTED_EXTENSIONS)], accept_multiple_files=True
    )
    if st.button("Save & ingest", disabled=not uploads, use_container_width=True):
        settings.raw_dir.mkdir(parents=True, exist_ok=True)
        for f in uploads:
            (settings.raw_dir / Path(f.name).name).write_bytes(f.getbuffer())  # .name strips any path parts
        log = io.StringIO()
        with st.spinner("Ingesting…"), redirect_stdout(log):
            try:
                run_ingest(rebuild=False)
            except SystemExit as e:
                print(e)
        st.code(log.getvalue().strip() or "Nothing to do.")
        st.button("Refresh file list", on_click=lambda: None)


# ---------- chat ----------

if "messages" not in st.session_state:
    st.session_state.messages = []

if not st.session_state.messages:
    st.markdown("### Ask a question about your documents")
    if chunk_count == 0:
        st.info("The document database is empty. Add files in the sidebar, or put them in `data/raw` and run `python -m src.ingest`.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(md(msg["content"]))
        if msg["role"] == "assistant":
            render_sources(msg)

question = st.chat_input("Ask a question…", disabled=chunk_count == 0)
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(md(question))

    with st.chat_message("assistant"):
        # Earlier answered turns, so follow-up questions make sense.
        history, pending_q = [], None
        for m in st.session_state.messages[:-1]:
            if m["role"] == "user":
                pending_q = m["content"]
            elif pending_q and not m.get("retrieval_only") and not m.get("error"):
                history.append((pending_q, m["content"]))
                pending_q = None
        history = history[-HISTORY_TURNS:]
        source = None if source_filter == "All files" else source_filter

        if retrieval_only:
            try:
                with st.spinner("Searching…"):
                    hits = retrieve(question, top_k=top_k, source=source)
            except SystemExit as e:
                st.error(str(e))
                st.stop()
            msg = {
                "role": "assistant",
                "content": f"_Retrieval only: {len(hits)} chunks found, no answer generated._",
                "hits": [hit_to_dict(h) for h in hits], "cited": [], "retrieval_only": True,
            }
            st.markdown(msg["content"])
            render_sources(msg)
            st.session_state.messages.append(msg)
            st.stop()

        status_line = st.empty()
        placeholder = st.empty()
        streamed: list[str] = []

        def on_text(s: str) -> None:
            if not streamed:
                status_line.empty()
            streamed.append(s)
            placeholder.markdown(md("".join(streamed)) + "▌")

        error = None
        try:
            # Follow-ups are rewritten into a standalone search query, then retrieve → answer → log.
            res = ask_question(question, channel="ui", history=history, top_k=top_k, source=source,
                               effort=effort, on_text=on_text, on_status=lambda s: status_line.caption(s))
        except SystemExit as e:  # e.g. empty database
            error = str(e)
        except anthropic.AuthenticationError:
            error = "Authentication failed: check ANTHROPIC_API_KEY in .env."
        except anthropic.RateLimitError:
            error = "Rate limited by the API. Wait a moment and try again."
        except anthropic.APIStatusError as e:
            error = f"API error {e.status_code}: {e.message}"
        except anthropic.APIConnectionError:
            error = "Couldn't reach the Claude API. Check your internet connection."

        if error:
            status_line.empty()
            placeholder.error(error)
            st.session_state.messages.append({"role": "assistant", "content": f"⚠️ {error}", "error": True})
            st.stop()

        result = res.answer
        status_line.empty()
        placeholder.markdown(md(result.text))
        meta = ""
        if result.model:
            meta = (f"{result.model} · {result.input_tokens:,} in / {result.output_tokens:,} out tokens"
                    f" · {res.total_ms / 1000:.1f}s")
            if res.cost_usd is not None:
                meta += f" · ~${res.cost_usd:.4f}"
        msg = {
            "role": "assistant", "content": result.text,
            "hits": [hit_to_dict(h) for h in result.hits], "cited": result.cited, "meta": meta,
            "search_query": res.search_query if res.search_query != question else None,
            "query_id": res.query_id,
        }
        render_sources(msg)
        st.session_state.messages.append(msg)
