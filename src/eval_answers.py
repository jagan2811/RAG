"""Evaluate end-to-end answer quality against eval/questions.jsonl.

    python -m src.eval_answers --check-judge          # 1. check the judge on known good/bad answers
    python -m src.eval_answers --approve-harness      # 2. approve the current code/settings (once, and after changes)
    python -m src.eval_answers                        # 3. run (variant "baseline")
    python -m src.eval_answers --variant v1 --reps 2  # after changing something, compare

Every question goes through the real pipeline (retrieve() then answer(), exactly
as the app does), then is scored on four separate metrics:

  correct        judge: matches expected_answer; for questions the docs can't
                 answer (expected_source null), passes only if it says so
  grounded       judge: every claim is supported by the retrieved chunks
  cited          no judge: answer cites at least one chunk (answerable only)
  retrieval_hit  no judge: the expected chunk was retrieved (answerable only)

Comparing `correct` with `retrieval_hit` tells you whether a wrong answer was a
retrieval problem (chunk never found) or a generation problem (chunk found,
answer still wrong).

Output, per variant, in eval/answers/<variant>/:
  results.jsonl        one row per (question, rep), appended as each finishes
  traces/<id>_rep<k>.json   the exact prompt and answer
  errors.jsonl         attempts that failed for infrastructure reasons (API
                       errors, timeouts, judge failures) - never scored as wrong
Re-running resumes: finished (question, rep) pairs are skipped.

Harness gate: the run refuses to start if the code or settings that shape
answers have changed since you last approved them, so two variants are never
compared under a silently different setup. Approve with --approve-harness.
"""

import argparse
import hashlib
import json
import math
import statistics
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import anthropic

from .pricing import PRICES
from .config import ROOT, settings
from .generate import SYSTEM_PROMPT, answer
from .judge import JudgeError, judge_correctness, judge_groundedness
from .retrieve import Hit, retrieve

FLOW_DIR = settings.eval_dir / "answers"
METRICS = [
    {"id": "correct", "kind": "binary", "label": "Correct"},
    {"id": "grounded", "kind": "binary", "label": "Grounded"},
    {"id": "cited", "kind": "binary", "label": "Cited"},
    {"id": "retrieval_hit", "kind": "binary", "label": "Retrieval hit"},
]
HARNESS_FILES = ["src/generate.py", "src/retrieve.py", "src/keyword_search.py", "src/reranker.py",
                 "src/embeddings.py", "src/judge.py", "src/eval_answers.py"]


# ---------- inputs ----------

def load_cases(path: Path) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"Questions file not found: {path}")
    cases, skipped, seen = [], 0, set()
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            q = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{path.name} line {n} is not valid JSON: {exc}")
        if str(q.get("question", "")).startswith("REPLACE") or not q.get("expected_answer"):
            skipped += 1
            continue
        q.setdefault("id", f"line{n}")
        if q["id"] in seen:
            raise SystemExit(f"Duplicate id {q['id']!r} in {path.name}")
        seen.add(q["id"])
        cases.append(q)
    if skipped:
        print(f"Skipped {skipped} line(s) that are placeholders or have no expected_answer.")
    return cases


# ---------- harness gate ----------

def harness_fingerprint(questions_path: Path) -> str:
    h = hashlib.sha256()
    for rel in HARNESS_FILES:
        h.update(rel.encode())
        h.update((ROOT / rel).read_bytes())
    h.update(questions_path.read_bytes())
    # Settings that change answers, so editing .env also requires re-approval.
    shaping = {k: getattr(settings, k) for k in ("llm_model", "llm_effort", "llm_max_tokens", "embedding_model",
                                                  "chunk_size", "chunk_overlap", "top_k", "retrieval_mode",
                                                  "rerank_model", "candidates", "judge_model")}
    h.update(json.dumps(shaping, sort_keys=True).encode())
    return h.hexdigest()


def load_state() -> dict:
    path = FLOW_DIR / "_state.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {
        "flow": "rag-answers",
        "metrics": METRICS,
        "perf_fields": [{"id": "latency_s", "label": "Latency", "unit": "s"}],
        "prices": {m: {"in": p[0], "out": p[1]} for m, p in PRICES.items()},
        "harness_paths": HARNESS_FILES,
    }


def save_state(state: dict) -> None:
    FLOW_DIR.mkdir(parents=True, exist_ok=True)
    (FLOW_DIR / "_state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")


# ---------- one case ----------

class CaseFailure(Exception):
    def __init__(self, failure_class: str, message: str, model: str = "", usage: dict | None = None):
        super().__init__(message)
        self.failure_class, self.model, self.usage = failure_class, model, usage or {}


def add_usage(a: dict, b: dict) -> dict:
    return {k: a.get(k, 0) + b.get(k, 0) for k in set(a) | set(b)}


def run_case(case: dict, rep: int, hits: list[Hit], app_client, judge_client) -> tuple[dict, list]:
    question = case["question"]
    answerable = bool(case.get("expected_source"))

    started = time.time()
    try:
        result = answer(question, hits=hits, client=app_client)
    except anthropic.APIError as exc:
        raise CaseFailure("api_error", f"{type(exc).__name__}: {exc}")
    latency = round(time.time() - started, 2)
    usage = {"input_tokens": result.input_tokens, "output_tokens": result.output_tokens,
             "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}

    row = {
        "prompt_id": case["id"], "rep": rep, "prompt": question,
        "tags": ["answerable" if answerable else "unanswerable", case.get("expected_source") or "none"],
        "stop_reason": result.stop_reason, "status": "ok",
        "grade": {}, "explanation": {},
        "answer": result.text, "retrieved": [h.location for h in hits],
        "model": result.model or None, "usage": usage, "latency_s": latency,
        "judge_model": settings.judge_model, "judge_usage": {},
    }
    trace = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(f"[{n}] {h.location}\n{h.text}" for n, h in enumerate(hits, 1))
         + f"\n\nQuestion: {question}"},
        {"role": "assistant", "content": result.text},
    ]

    # Outcomes that aren't a scorable answer: counted and shown, but kept out of the means.
    if result.model and result.model != settings.llm_model:
        row["status"] = "fallback"  # a refusal fallback answered on another model
        return row, trace
    if result.stop_reason == "refusal":
        row["status"] = "refusal"
        return row, trace
    if result.stop_reason == "max_tokens":
        row["status"] = "truncated"
        return row, trace

    grade, expl, judge_usage = {}, {}, {}
    try:
        c = judge_correctness(judge_client, question, case["expected_answer"], result.text, answerable)
        g = judge_groundedness(judge_client, result.text, [(h.location, h.text) for h in hits])
    except (JudgeError, anthropic.APIError) as exc:
        raise CaseFailure("grader_error", f"{type(exc).__name__}: {exc}", result.model, usage)
    for v in (c, g):
        if v.model != settings.judge_model:
            raise CaseFailure("grader_error", f"judge served by {v.model}, expected {settings.judge_model}",
                              result.model, usage)
        judge_usage = add_usage(judge_usage, v.usage)
    grade["correct"], expl["correct"] = int(c.passed), c.reason
    grade["grounded"], expl["grounded"] = int(g.passed), g.reason

    if answerable:
        grade["cited"] = int(bool(result.cited))
        grade["retrieval_hit"] = int(any(
            h.covers(case["expected_source"], case.get("expected_page"), case.get("expected_text")) for h in hits))

    row.update(grade=grade, explanation=expl, judge_usage=judge_usage)
    return row, trace


# ---------- run ----------

def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def append_jsonl(path: Path, obj: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def run(args) -> None:
    cases = load_cases(args.questions)
    if args.limit:
        cases = cases[: args.limit]
    if not cases:
        raise SystemExit(f"No usable questions in {args.questions} (each needs question + expected_answer).")

    state = load_state()
    fingerprint = harness_fingerprint(args.questions)
    if state.get("harness_sha") != fingerprint:
        what = "has not been approved yet" if "harness_sha" not in state else "changed since you last approved it"
        print(f"The eval setup {what} (code in {', '.join(HARNESS_FILES)}, the questions file, or "
              f"model/retrieval settings). Results from different setups aren't comparable.\n"
              f"Review the change, then run:  python -m src.eval_answers --approve-harness")
        sys.exit(2)

    out = FLOW_DIR / args.variant
    (out / "traces").mkdir(parents=True, exist_ok=True)
    results_path, errors_path = out / "results.jsonl", out / "errors.jsonl"
    done = {(r["prompt_id"], r["rep"]) for r in read_jsonl(results_path)}
    todo = [(c, rep) for c in cases for rep in range(args.reps) if (c["id"], rep) not in done]
    print(f"Variant '{args.variant}': {len(cases)} questions × {args.reps} rep(s); "
          f"{len(todo)} to run, {len(done)} already done. Answers: {settings.llm_model}, judge: {settings.judge_model}.")

    if todo:
        # Retrieval is deterministic and local: do it once per question, up front.
        hits_by_id = {c["id"]: retrieve(c["question"]) for c in {c["id"]: c for c, _ in todo}.values()}
        client_opts = dict(max_retries=4, timeout=args.timeout_s)  # SDK retries 429/5xx with jittered backoff
        app_client, judge_client = anthropic.Anthropic(**client_opts), anthropic.Anthropic(**client_opts)

        started_at: dict[tuple, float] = {}
        lock = threading.Lock()

        def task(case, rep):
            with lock:
                started_at[(case["id"], rep)] = time.time()
            return run_case(case, rep, hits_by_id[case["id"]], app_client, judge_client)

        t_run = time.time()
        finished = failed = 0
        pool = ThreadPoolExecutor(max_workers=args.concurrency)
        pending = {pool.submit(task, c, rep): (c["id"], rep) for c, rep in todo}
        try:
            while pending:
                done_now, _ = wait(pending, timeout=1, return_when=FIRST_COMPLETED)
                for fut in done_now:
                    key = pending.pop(fut)
                    try:
                        row, trace = fut.result()
                    except CaseFailure as f:
                        failed += 1
                        append_jsonl(errors_path, {"prompt_id": key[0], "rep": key[1], "failure_class": f.failure_class,
                                                   "message": str(f), "model": f.model or None, "usage": f.usage})
                        print(f"  ! {key[0]} rep{key[1]}: {f.failure_class}: {f}")
                        continue
                    except Exception as exc:  # a bug in the harness, not a model failure
                        failed += 1
                        append_jsonl(errors_path, {"prompt_id": key[0], "rep": key[1], "failure_class": "harness_error",
                                                   "message": f"{type(exc).__name__}: {exc}"})
                        print(f"  ! {key[0]} rep{key[1]}: harness_error: {type(exc).__name__}: {exc}")
                        continue
                    append_jsonl(results_path, row)
                    (out / "traces" / f"{key[0]}_rep{key[1]}.json").write_text(
                        json.dumps(trace, indent=2, ensure_ascii=False), encoding="utf-8")
                    finished += 1
                    marks = " ".join(f"{k}={v}" for k, v in row["grade"].items()) or row["status"]
                    print(f"  {finished + failed}/{len(todo)} {key[0]} rep{key[1]}: {marks}")

                now = time.time()
                for fut, key in list(pending.items()):  # hard wall-clock ceiling per case
                    if key in started_at and now - started_at[key] > args.timeout_s:
                        pending.pop(fut)
                        failed += 1
                        append_jsonl(errors_path, {"prompt_id": key[0], "rep": key[1], "failure_class": "timeout",
                                                   "message": f"exceeded {args.timeout_s}s"})
                        print(f"  ! {key[0]} rep{key[1]}: timeout after {args.timeout_s}s")
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        print(f"Ran {finished + failed} attempts in {time.time() - t_run:.0f}s ({failed} failed, see errors.jsonl).")

    summarize(out, {c["id"] for c in cases}, args.reps)


# ---------- summary ----------

def cost_of(model: str | None, usage: dict) -> float:
    price = PRICES.get(model or "")
    if not price or not usage:
        return 0.0
    inp = (usage.get("input_tokens", 0) + 1.25 * usage.get("cache_creation_input_tokens", 0)
           + 0.1 * usage.get("cache_read_input_tokens", 0))
    return inp / 1e6 * price[0] + usage.get("output_tokens", 0) / 1e6 * price[1]


def summarize(out: Path, ids: set[str], reps: int) -> None:
    rows = [r for r in read_jsonl(out / "results.jsonl") if r["prompt_id"] in ids and r["rep"] < reps]
    if not rows:
        print("No results yet.")
        return
    scored = [r for r in rows if r["status"] == "ok"]
    done_keys = {(r["prompt_id"], r["rep"]) for r in rows}
    open_errors = [e for e in read_jsonl(out / "errors.jsonl")
                   if e["prompt_id"] in ids and e["rep"] < reps and (e["prompt_id"], e["rep"]) not in done_keys]
    by_status: dict[str, int] = {}
    for r in rows:
        by_status[r["status"]] = by_status.get(r["status"], 0) + 1

    print(f"\n=== {out.name}: {len(rows)} results "
          f"({', '.join(f'{n} {s}' for s, n in sorted(by_status.items()))}), {len(open_errors)} unresolved errors ===")
    for m in METRICS:
        vals = [r["grade"][m["id"]] for r in scored if m["id"] in r["grade"]]
        if not vals:
            continue
        p = sum(vals) / len(vals)
        ci = 1.96 * math.sqrt(p * (1 - p) / len(vals)) if len(vals) > 1 else float("nan")
        print(f"  {m['label']:<14} {p:6.1%}  ±{ci:.0%}  (n={len(vals)})")

    # Split correctness by cause, for answerable questions.
    ans = [r for r in scored if "retrieval_hit" in r["grade"]]
    if ans:
        missed = sum(1 for r in ans if not r["grade"]["retrieval_hit"])
        gen_fail = sum(1 for r in ans if r["grade"]["retrieval_hit"] and not r["grade"]["correct"])
        print(f"  Wrong answers: {gen_fail} with the right chunk retrieved (generation), "
              f"{missed} where it wasn't retrieved (retrieval)")

    app_cost = sum(cost_of(r["model"], r["usage"]) for r in rows)
    judge_cost = sum(cost_of(r["judge_model"], r["judge_usage"]) for r in rows)
    lat = [r["latency_s"] for r in scored if r.get("model")]
    tokens_out = [r["usage"]["output_tokens"] for r in rows if r.get("model")]
    if lat:
        print(f"  Latency median {statistics.median(lat):.1f}s (max {max(lat):.1f}s); "
              f"output tokens median {statistics.median(tokens_out):.0f}")
    print(f"  Cost: ${app_cost:.4f} answers + ${judge_cost:.4f} judging = ${app_cost + judge_cost:.4f}")

    fails = [r for r in scored if not all(r["grade"].values())]
    if fails:
        print("\nFailures:")
        for r in fails:
            bad = [k for k, v in r["grade"].items() if not v]
            print(f"  [{r['prompt_id']} rep{r['rep']}] {r['prompt']}")
            for k in bad:
                print(f"      {k}: {r['explanation'].get(k, '(programmatic check)')}")
    print(f"\nDetails: {out / 'results.jsonl'}  (transcripts in {out / 'traces'})")


# ---------- judge self-check ----------

def check_judge(args) -> None:
    """Known-good and known-bad answers through the judge; it should pass/fail them as labelled."""
    cases = [c for c in load_cases(args.questions) if c.get("expected_source")][: args.limit or 5]
    if not cases:
        raise SystemExit("Need at least one answerable question (with expected_source) to check the judge.")
    client = anthropic.Anthropic(max_retries=4, timeout=args.timeout_s)
    # (metric, case, candidate answer, should the judge pass it?, label)
    probes: list[tuple[str, dict, str, bool, str]] = []
    for i, c in enumerate(cases):
        other = cases[(i + 1) % len(cases)]["expected_answer"] if len(cases) > 1 else "The sky is green."
        probes += [
            ("correct", c, c["expected_answer"], True, "reference answer"),
            ("correct", c, "", False, "empty answer"),
            ("correct", c, "I don't know.", False, '"I don\'t know"'),
            ("correct", c, other, False, "answer to a different question"),
            ("grounded", c, "This policy was introduced by the founder in 1987 after a court ruling.", False,
             "fabricated claim"),
            ("grounded", c, "The documents don't contain information about this.", True, "says info is missing"),
        ]

    sources = {c["id"]: [(h.location, h.text) for h in retrieve(c["question"])] for c in cases}
    agree = 0
    for metric, c, candidate, expected, label in probes:
        try:
            if metric == "correct":
                v = judge_correctness(client, c["question"], c["expected_answer"], candidate, True)
            else:
                v = judge_groundedness(client, candidate, sources[c["id"]])
        except (JudgeError, anthropic.APIError) as exc:
            print(f"  ERROR [{c['id']}] {metric} / {label}: {exc}")
            continue
        ok = v.passed == expected
        agree += ok
        print(f"  {'ok ' if ok else 'BAD'} [{c['id']}] {metric:<8} {label:<32} judge={'pass' if v.passed else 'fail'}"
              + ("" if ok else f"  <- expected {'pass' if expected else 'fail'}: {v.reason}"))
    print(f"\nJudge agreed on {agree}/{len(probes)} known cases. "
          + ("Good." if agree == len(probes) else "Look at the BAD lines before trusting its scores."))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", type=Path, default=settings.eval_dir / "questions.jsonl")
    parser.add_argument("--variant", default="baseline", help="results folder name: baseline, v1, v2, ...")
    parser.add_argument("--reps", type=int, default=1, help="runs per question (more = tighter error bars)")
    parser.add_argument("--limit", type=int, help="only the first N questions (for a quick pilot)")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--timeout-s", type=float, default=180, help="hard ceiling per question")
    parser.add_argument("--approve-harness", action="store_true", help="approve the current code + settings")
    parser.add_argument("--check-judge", action="store_true", help="test the judge on known good/bad answers")
    parser.add_argument("--summary", action="store_true", help="only print the summary of existing results")
    args = parser.parse_args()

    if args.variant != "baseline" and not (args.variant[0] == "v" and args.variant[1:].isdigit()):
        raise SystemExit("--variant must be 'baseline' or v1, v2, ... (so the report tools recognise it)")

    if args.approve_harness:
        state = load_state()
        state["harness_sha"] = harness_fingerprint(args.questions)
        save_state(state)
        print(f"Approved current setup ({settings.llm_model}, effort {settings.llm_effort}, top_k {settings.top_k}, "
              f"judge {settings.judge_model}). Now run: python -m src.eval_answers")
    elif args.check_judge:
        check_judge(args)
    elif args.summary:
        summarize(FLOW_DIR / args.variant, {c["id"] for c in load_cases(args.questions)}, args.reps)
    else:
        run(args)


if __name__ == "__main__":
    main()
