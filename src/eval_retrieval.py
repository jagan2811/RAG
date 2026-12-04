"""Measure retrieval quality against eval/questions.jsonl.

    python -m src.eval_retrieval              # uses eval/questions.jsonl, k = TOP_K
    python -m src.eval_retrieval --k 10
    python -m src.eval_retrieval --questions path/to/other.jsonl

A question counts as a hit at rank r if the r-th retrieved chunk comes from
`expected_source`, and also contains `expected_page` and `expected_text` when
those are given. `expected_text` (a short phrase from the answer, e.g.
"24 days of paid annual leave") is the most precise check: use it for any file
with several sections. Questions without `expected_source` (e.g. ones the docs
can't answer) are skipped here and used later for answer evaluation.

Metrics:
  hit@1, hit@3, hit@k  share of questions with a correct chunk in the top 1 / 3 / k
  MRR                  mean of 1/rank of the first correct chunk (0 if none)

Each run is saved to eval/results/retrieval_<timestamp>.csv so you can
compare runs after changing chunking, models or retrieval settings.
"""

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

from .config import settings
from .retrieve import retrieve
from .vectorstore import get_collection


def load_questions(path: Path) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"Questions file not found: {path}")
    questions, skipped = [], 0
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            q = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{path.name} line {n} is not valid JSON: {exc}")
        if q.get("question", "").startswith("REPLACE") or not q.get("expected_source"):
            skipped += 1
            continue
        questions.append(q)
    if skipped:
        print(f"Skipped {skipped} line(s) that are placeholders or have no expected_source.")
    return questions


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", type=Path, default=settings.eval_dir / "questions.jsonl")
    parser.add_argument("--k", type=int, default=settings.top_k)
    parser.add_argument("--quiet", action="store_true", help="don't list the misses")
    parser.add_argument("--mode", choices=["vector", "hybrid"], help="override RETRIEVAL_MODE")
    parser.add_argument("--rerank", metavar="MODEL", help="override RERANK_MODEL ('' = off)")
    args = parser.parse_args()
    mode = args.mode or settings.retrieval_mode
    rerank = settings.rerank_model if args.rerank is None else args.rerank

    questions = load_questions(args.questions)
    if not questions:
        raise SystemExit(f"No usable questions in {args.questions}. See README for the format.")

    known_sources = {m["source"] for m in get_collection().get(include=["metadatas"])["metadatas"]}
    unknown = sorted({q["expected_source"] for q in questions} - known_sources)
    if unknown:
        print(f"Warning: expected_source not found in the DB (typo, or not ingested?): {', '.join(unknown)}")

    rows = []
    for q in questions:
        hits = retrieve(q["question"], top_k=args.k, mode=mode, rerank_model=rerank)
        rank = next(
            (
                i
                for i, h in enumerate(hits, 1)
                if h.covers(q["expected_source"], q.get("expected_page"), q.get("expected_text"))
            ),
            None,
        )
        expected = q["expected_source"]
        if q.get("expected_page"):
            expected += f" p.{q['expected_page']}"
        if q.get("expected_text"):
            expected += f' "{q["expected_text"]}"'
        rows.append(
            {
                "id": q.get("id", ""),
                "question": q["question"],
                "expected": expected,
                "rank": rank or "",
                "top_hit": hits[0].location if hits else "",
                "top_score": f"{hits[0].score:.3f}" if hits else "",
                "retrieved": " | ".join(h.location for h in hits),
            }
        )

    n = len(rows)
    ranks = [r["rank"] for r in rows]
    hit_at = lambda c: sum(1 for r in ranks if r and r <= c) / n
    mrr = sum(1 / r for r in ranks if r) / n

    misses = [r for r in rows if not r["rank"]]
    if misses and not args.quiet:
        print(f"\nMisses ({len(misses)}):")
        for r in misses:
            print(f"  [{r['id']}] {r['question']}")
            print(f"      expected: {r['expected']}")
            print(f"      got:      {r['retrieved']}")

    late = [r for r in rows if r["rank"] and r["rank"] > 1]
    if late and not args.quiet:
        print(f"\nFound, but not ranked first ({len(late)}):")
        for r in late:
            print(f"  [{r['id']}] rank {r['rank']}: {r['question']}  (top hit: {r['top_hit']})")

    print(f"\n{n} questions, k={args.k}, mode={mode}, rerank={rerank or 'off'}, "
          f"embed={settings.embedding_model}, chunk={settings.chunk_size}/{settings.chunk_overlap}")
    print(f"  hit@1  {hit_at(1):6.1%}")
    print(f"  hit@3  {hit_at(3):6.1%}")
    print(f"  hit@{args.k:<2} {hit_at(args.k):6.1%}")
    print(f"  MRR    {mrr:6.3f}")

    out_dir = settings.eval_dir / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"retrieval_{datetime.now():%Y%m%d_%H%M%S}.csv"
    with out.open("w", newline="", encoding="utf-8-sig") as f:  # BOM so Excel reads UTF-8
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nPer-question results: {out}")


if __name__ == "__main__":
    main()
