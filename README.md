# RAG System

Answer questions over your own documents, with citations.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt -c constraints.txt
Copy-Item .env.example .env   # then add ANTHROPIC_API_KEY
```

## Ingest documents

Put PDF / TXT / MD files (subfolders are fine) in `data/raw/`, then:

```powershell
python -m src.ingest              # add new/changed files, drop deleted ones
python -m src.ingest --stats      # chunks per file, token sizes
python -m src.ingest --show 3     # print 3 random chunks (add --source file.pdf)
python -m src.ingest --rebuild    # wipe and re-ingest (needed after changing EMBEDDING_MODEL or chunk settings)
```

Re-running is cheap: unchanged files are skipped by SHA-256 hash. Scanned PDFs
with no text layer are reported and skipped (they need OCR).

## Search and measure retrieval

```powershell
python -m src.retrieve "How many leave days do I get?"          # top 5 chunks with scores
python -m src.retrieve "warranty period" --k 3 --source warranty.pdf --full
python -m src.eval_retrieval                                    # hit@1 / hit@3 / hit@k / MRR
```

Each evaluation run is saved to `eval/results/retrieval_<timestamp>.csv`; compare
runs before and after any change. Fix retrieval before working on prompts.

### How retrieval works

| Stage | Setting (`.env`) | Default | What it adds |
|---|---|---|---|
| Vector search | `EMBEDDING_MODEL` | bge-small | finds chunks with similar meaning |
| + keyword search | `RETRIEVAL_MODE=hybrid` | on | BM25 catches exact terms (codes, names, numbers); merged by reciprocal rank fusion |
| + reranker | `RERANK_MODEL` | ms-marco-MiniLM-L-6 | a cross-encoder reads question + chunk together and re-orders the top `CANDIDATES` (20) |
| Follow-up rewriting (chat) | `REWRITE_MODEL` | claude-haiku-5-5 | turns "what about part-time staff?" into a standalone search query |

Compare setups on your own questions before changing defaults:

```powershell
python -m src.eval_retrieval --mode vector --rerank ""
python -m src.eval_retrieval --mode hybrid --rerank ""
python -m src.eval_retrieval                         # current defaults (hybrid + rerank)
```

Trade-offs: reranking costs ~1 s per question on CPU (set `RERANK_MODEL=` to
turn it off, or lower `CANDIDATES`). The default reranker is English-only; for
other languages try `BAAI/bge-reranker-v2-m3` (larger, slower). Keyword search
uses only light plural stemming, so word-form mismatches can rank wrong chunks
first; the reranker corrects most of these.

## Ask questions

```powershell
python -m src.ask "How many leave days do I get?"
python -m src.ask "What does the warranty cover?" --k 8 --show-context
```

The answer streams in, with `[n]` markers after each cited passage, then a
Sources list and the token count / estimated cost. Answers come only from
the retrieved chunks; if they don't contain the answer, it says so.

Settings in `.env`: `LLM_MODEL` (default `claude-opus-5-5`), `LLM_EFFORT`
(`low` / `medium` / `high`; default `medium`). Requests opt in to server-side
refusal fallbacks (`fallbacks="default"`): if a safety classifier declines a
request, the API retries it on a fallback model within the same call.

## Chat UI

```powershell
streamlit run src/app.py
```

Opens at http://localhost:8501. The first start takes up to a minute while
PyTorch and the embedding model load; after that it's quick.

- Answers stream in with `[n]` markers; expand a source to see the exact chunk.
- Follow-up questions work: they're rewritten into a standalone search query
  (shown as "Searched for: …"), and the last 3 answered turns are sent to Claude.
- Sidebar: chunks to retrieve, limit search to one file, effort, clear chat,
  and upload + ingest new files.
- **Retrieval only** mode shows the chunks that would be sent without calling
  Claude: free, and the only mode available without an API key.

## Evaluate answer quality

Runs every question in `eval/questions.jsonl` through the real pipeline
(retrieve → answer) and scores four separate metrics:

| Metric | How | Meaning |
|---|---|---|
| Correct | judge (`claude-haiku-5-5`) | matches `expected_answer`; for unanswerable questions, says the docs don't cover it |
| Grounded | judge | every claim is supported by the retrieved chunks (no hallucination) |
| Cited | code | cites at least one chunk (answerable questions) |
| Retrieval hit | code | the expected chunk was retrieved (answerable questions) |

```powershell
python -m src.eval_answers --check-judge       # 1. judge must pass/fail known answers correctly
python -m src.eval_answers --approve-harness   # 2. approve current code + settings
python -m src.eval_answers --limit 5           # 3. small pilot: read the results first
python -m src.eval_answers                     # 4. full baseline
python -m src.eval_answers --variant v1        # after a change (re-approve first)
```

Results go to `eval/answers/<variant>/` (`results.jsonl`, `traces/`,
`errors.jsonl`). Re-running resumes where it stopped. Infrastructure failures
(API errors, timeouts, judge failures) go to `errors.jsonl` and are never
counted as wrong answers; truncated, refused and fallback-model answers are
shown but left out of the scores. The summary splits wrong answers into
retrieval failures and generation failures, with ±95% error bars. Differences
between variants smaller than those error bars are noise: add questions or
use `--reps 2`.

The harness gate refuses to run if the code, questions or model/retrieval
settings changed since `--approve-harness`, so variants are never compared
under a silently different setup. Change the judge with `JUDGE_MODEL` in `.env`.

## REST API

```powershell
python -m src.api        # http://127.0.0.1:8080/docs for interactive docs
```

Needs API keys in `.env` (it refuses to start without them):

```
API_KEYS=frontend:<key>,alice:<key>
ADMIN_API_KEYS=ops:<key>          # can also upload documents / run ingestion
```

Generate keys with `python -c "import secrets; print(secrets.token_urlsafe(32))"`.
Send them as `Authorization: Bearer <key>` or `X-API-Key: <key>`.

| Endpoint | Auth | Purpose |
|---|---|---|
| `GET /health` | none | status + chunk count |
| `POST /search` | user | `{"question", "top_k"?, "source"?}` → ranked chunks |
| `POST /ask` | user | `{"question", "history"?, "top_k"?, "source"?, "effort"?, "stream"?}` → answer, citations, sources, `query_id`, cost |
| `POST /feedback` | user | `{"query_id", "rating": 1 \| -1, "comment"?}` |
| `GET /documents` | user | ingested files with chunk counts |
| `POST /documents` | admin | multipart upload of PDF/TXT/MD (≤50 MB each), then ingest |
| `POST /ingest` | admin | re-scan `data/raw` and ingest changes |

With `"stream": true`, `/ask` returns server-sent events: `retrieved`
(chunks), many `text` (answer pieces, including `[n]` markers), then `done`
(full payload) or `error`.

```powershell
$h = @{ Authorization = "Bearer <key>" }
Invoke-RestMethod -Method Post http://127.0.0.1:8080/ask -Headers $h -ContentType application/json -Body '{"question": "How many leave days do I get?"}'
```

## Query log and feedback

Every question from the API, chat UI and CLI is logged to
`data/logs/queries.db` (answer, sources, latency, tokens, cost). The chat UI
shows 👍/👎 under each answer; the API takes `/feedback`.

```powershell
python -m src.querylog --stats --days 7     # volume, latency, cost, % helpful
python -m src.querylog --recent 20
python -m src.querylog --export-bad eval/to_review.jsonl   # 👎 answers → eval cases to fill in
```

Questions can contain sensitive data: set `LOG_QUERIES=false` to disable, and
protect `data/logs/`. Eval runs are never logged.

## Docker

```powershell
docker compose up -d --build
```

Runs three containers: `chroma` (vector DB server), `api` (port 8080) and
`ui` (port 8501). Both ports are bound to localhost only. Documents go in
`./data/raw` on the host; after adding files, ingest via the API:

```powershell
Invoke-RestMethod -Method Post http://127.0.0.1:8080/ingest -Headers @{ Authorization = "Bearer <admin key>" }
```

Settings come from `.env`. The image contains the embedding and reranker
models, so nothing is downloaded at startup. Vectors and the query log live in
Docker volumes (`chroma-data`, `logs`); back those up.

Before exposing it beyond this machine: put an HTTPS reverse proxy (Caddy,
nginx) in front, set `UI_PASSWORD` (the chat UI has no other login), and
use long random API keys. There is no rate limiting: every `/ask` spends
Claude credits, so only hand keys to trusted clients.

Outside Docker, everything keeps using local Chroma files (`data/chroma`).
Set `CHROMA_HOST`/`CHROMA_PORT` to point the API, UI and CLI at a Chroma
server instead.

## Layout

| Path | Purpose |
|---|---|
| `data/raw/` | Put your source documents here (PDF, TXT, MD) |
| `data/chroma/` | Vector database (generated) |
| `src/config.py` | All settings: models, chunk size, top_k |
| `src/ingest.py` | Load → chunk → embed → store; CLI entry point |
| `src/loaders.py` | PDF/TXT/MD loading, header/footer stripping, text cleanup |
| `src/chunking.py` | Sentence-based packing with overlap, section tracking |
| `src/embeddings.py` | Embedding model, tokenizer, query/document encoding |
| `src/vectorstore.py` | Chroma collection (cosine), model-mismatch guard |
| `src/retrieve.py` | `retrieve()`: vector → hybrid fusion → rerank → top k; search CLI |
| `src/keyword_search.py` | In-memory BM25 index over the stored chunks |
| `src/reranker.py` | Cross-encoder reranking |
| `src/rewrite.py` | Rewrites chat follow-ups into standalone queries |
| `src/service.py` | Full ask flow (rewrite → retrieve → answer → log), shared by API, UI, CLI |
| `src/api.py` | FastAPI REST API with API-key auth and streaming |
| `src/querylog.py` | SQLite query log, feedback, stats and export |
| `src/pricing.py` | Token prices for cost estimates |
| `Dockerfile`, `docker-compose.yml` | Container image and 3-service deployment |
| `constraints.txt` | Exact dependency versions for reproducible installs |
| `src/eval_retrieval.py` | Retrieval metrics against `eval/questions.jsonl` |
| `src/generate.py` | `answer()`: chunks → Claude document blocks with citations, streamed |
| `src/ask.py` | Question-answering CLI |
| `src/app.py` | Streamlit chat UI |
| `eval/questions.jsonl` | Test questions, one JSON object per line |
| `src/eval_answers.py` | Answer-quality evaluation runner |
| `src/judge.py` | Correctness and groundedness judges (structured output) |
| `eval/answers/` | Answer-eval results per variant (generated) |

## Eval set format

One line per question in `eval/questions.jsonl`:

```json
{"id": "q001", "question": "...", "expected_source": "file.pdf", "expected_page": 3, "expected_text": "...", "expected_answer": "..."}
```

| Field | Required | Used for |
|---|---|---|
| `question` | yes | what a real user would type |
| `expected_source` | for retrieval eval | file path relative to `data/raw/`; `null` for questions the docs can't answer |
| `expected_page` | optional | PDF page the answer is on |
| `expected_text` | recommended | short phrase that must appear in the retrieved chunk (most precise check) |
| `expected_answer` | for answer eval (Phase 6) | the correct answer in a sentence |

Include a few questions the documents *can't* answer, to check the system says so.
