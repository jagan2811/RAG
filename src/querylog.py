"""Query log and user feedback, stored in SQLite.

Every question asked through the API, chat UI or CLI is logged with its
answer, sources, latency, tokens and estimated cost; users can rate answers
thumbs up/down. Questions can contain personal or sensitive data: set
LOG_QUERIES=false to turn logging off, and treat data/logs/ accordingly.

    python -m src.querylog --stats              # usage, cost, latency, feedback (last 7 days)
    python -m src.querylog --stats --days 30
    python -m src.querylog --recent 20          # latest questions
    python -m src.querylog --export-bad eval/to_review.jsonl
        # thumbs-down answers in eval-question format: fill in the expected
        # fields, then add the lines to eval/questions.jsonl
"""

import argparse
import json
import sqlite3
import statistics
import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .config import settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS queries (
    id TEXT PRIMARY KEY,
    ts TEXT NOT NULL,               -- UTC ISO timestamp
    channel TEXT NOT NULL,          -- api | ui | cli
    user TEXT,                      -- API key name, if any
    question TEXT NOT NULL,
    search_query TEXT,              -- rewritten query, when different from question
    answer TEXT,
    cited TEXT,                     -- JSON list of cited locations
    retrieved TEXT,                 -- JSON list of retrieved locations
    model TEXT,
    input_tokens INTEGER,
    output_tokens INTEGER,
    cost_usd REAL,
    retrieval_ms INTEGER,
    total_ms INTEGER,
    status TEXT NOT NULL,           -- ok | no_hits | refusal | truncated | error
    error TEXT,
    feedback INTEGER,               -- 1 = helpful, -1 = not helpful
    feedback_comment TEXT,
    feedback_ts TEXT
);
CREATE INDEX IF NOT EXISTS idx_queries_ts ON queries(ts);
"""


def _db_path() -> Path:
    return settings.log_db


def _connect() -> sqlite3.Connection:
    path = _db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=10)
    conn.execute("PRAGMA journal_mode=WAL")  # readers don't block the writer
    conn.executescript(SCHEMA)
    conn.row_factory = sqlite3.Row
    return conn


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log_query(**fields) -> str:
    """Insert one query row; returns its id (also returned when logging is off, for feedback calls)."""
    qid = uuid.uuid4().hex
    if not settings.log_queries:
        return qid
    row = {"id": qid, "ts": _now(), **fields}
    for key in ("cited", "retrieved"):
        if key in row and not isinstance(row[key], str):
            row[key] = json.dumps(row[key], ensure_ascii=False)
    cols = ", ".join(row)
    with _connect() as conn:
        conn.execute(f"INSERT INTO queries ({cols}) VALUES ({', '.join('?' * len(row))})", list(row.values()))
    return qid


def set_feedback(query_id: str, rating: int, comment: str | None = None) -> bool:
    """Record 1 (helpful) or -1 (not helpful). Returns False if the query id is unknown."""
    if rating not in (1, -1):
        raise ValueError("rating must be 1 or -1")
    if not settings.log_queries:
        return False
    with _connect() as conn:
        cur = conn.execute(
            "UPDATE queries SET feedback = ?, feedback_comment = ?, feedback_ts = ? WHERE id = ?",
            (rating, comment, _now(), query_id),
        )
        return cur.rowcount == 1


# ---------- reporting ----------

def _rows(days: int) -> list[sqlite3.Row]:
    since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds")
    with _connect() as conn:
        return conn.execute("SELECT * FROM queries WHERE ts >= ? ORDER BY ts", (since,)).fetchall()


def print_stats(days: int) -> None:
    rows = _rows(days)
    if not rows:
        print(f"No queries logged in the last {days} days ({_db_path()}).")
        return
    by_status: dict[str, int] = {}
    by_channel: dict[str, int] = {}
    for r in rows:
        by_status[r["status"]] = by_status.get(r["status"], 0) + 1
        by_channel[r["channel"]] = by_channel.get(r["channel"], 0) + 1
    ok = [r for r in rows if r["status"] == "ok"]
    rated = [r for r in rows if r["feedback"] is not None]
    up = sum(1 for r in rated if r["feedback"] == 1)
    cost = sum(r["cost_usd"] or 0 for r in rows)

    print(f"Last {days} days: {len(rows)} questions "
          f"({', '.join(f'{n} {c}' for c, n in sorted(by_channel.items()))})")
    print(f"  Status:   {', '.join(f'{n} {s}' for s, n in sorted(by_status.items()))}")
    if ok:
        total = [r["total_ms"] for r in ok if r["total_ms"] is not None]
        retr = [r["retrieval_ms"] for r in ok if r["retrieval_ms"] is not None]
        if total:
            p90 = sorted(total)[int(0.9 * (len(total) - 1))]
            print(f"  Latency:  median {statistics.median(total) / 1000:.1f}s, p90 {p90 / 1000:.1f}s "
                  f"(retrieval median {statistics.median(retr) / 1000:.2f}s)")
    print(f"  Cost:     ${cost:.4f} total, ${cost / len(rows):.4f} per question")
    if rated:
        print(f"  Feedback: {len(rated)} rated, {up} 👍 / {len(rated) - up} 👎 ({up / len(rated):.0%} helpful)")
    else:
        print("  Feedback: none yet")
    no_answer = [r for r in rows if r["status"] == "no_hits"]
    if no_answer:
        print(f"  {len(no_answer)} question(s) found no relevant chunks: possible gaps in your documents.")


def print_recent(n: int) -> None:
    with _connect() as conn:
        rows = conn.execute("SELECT * FROM queries ORDER BY ts DESC LIMIT ?", (n,)).fetchall()
    for r in rows:
        fb = {1: "👍", -1: "👎"}.get(r["feedback"], "  ")
        ms = f"{r['total_ms'] / 1000:.1f}s" if r["total_ms"] is not None else "-"
        print(f"{r['ts']}  {fb} {r['channel']:<3} {r['status']:<9} {ms:>6}  {r['question'][:90]}")
        if r["feedback_comment"]:
            print(f"{'':>27}comment: {r['feedback_comment']}")


def export_bad(path: Path) -> None:
    with _connect() as conn:
        rows = conn.execute("SELECT * FROM queries WHERE feedback = -1 ORDER BY ts").fetchall()
    if not rows:
        print("No thumbs-down answers to export.")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({
                "id": f"fb_{r['id'][:8]}",
                "question": r["question"],
                "expected_source": "FILL IN (file the answer is in, or null if the docs don't cover it)",
                "expected_text": "FILL IN (short phrase from the correct chunk)",
                "expected_answer": "FILL IN (the correct answer)",
                "_bad_answer": r["answer"],
                "_user_comment": r["feedback_comment"],
            }, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} thumbs-down question(s) to {path}. Fill in the FILL IN fields, delete the "
          f"_bad_answer/_user_comment keys, then append the lines to eval/questions.jsonl.")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stats", action="store_true")
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--recent", type=int, metavar="N")
    parser.add_argument("--export-bad", type=Path, metavar="FILE")
    args = parser.parse_args()
    if args.recent:
        print_recent(args.recent)
    elif args.export_bad:
        export_bad(args.export_bad)
    else:
        print_stats(args.days)


if __name__ == "__main__":
    main()
