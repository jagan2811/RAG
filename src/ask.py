"""Ask a question and get a cited answer, streamed to the terminal.

    python -m src.ask "How many leave days do I get?"
    python -m src.ask "What does the warranty cover?" --k 8 --show-context
"""

import argparse
import sys

import anthropic

from .config import settings
from .service import ask_question


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question")
    parser.add_argument("--k", type=int, default=settings.top_k, help="chunks to retrieve")
    parser.add_argument("--source", help="only search this file")
    parser.add_argument("--show-context", action="store_true", help="print the chunks sent to Claude")
    args = parser.parse_args()

    def show_hits(hits, _query):
        if args.show_context:
            for n, h in enumerate(hits, 1):
                print(f"--- [{n}] {h.location}  ({h.score_kind} {h.score:.3f})\n{h.text}\n")
            print("=" * 60)

    try:
        res = ask_question(args.question, channel="cli", top_k=args.k, source=args.source,
                           on_hits=show_hits, on_text=lambda s: print(s, end="", flush=True))
    except anthropic.AuthenticationError:
        raise SystemExit("\nAuthentication failed: put a valid ANTHROPIC_API_KEY in .env")
    except anthropic.RateLimitError:
        raise SystemExit("\nRate limited by the API. Wait a moment and try again.")
    except anthropic.APIStatusError as e:
        raise SystemExit(f"\nAPI error {e.status_code}: {e.message}")
    except anthropic.APIConnectionError:
        raise SystemExit("\nCouldn't reach the Claude API. Check your internet connection.")
    except TypeError as e:
        if "api_key" in str(e) or "authentication" in str(e).lower():
            raise SystemExit("No API key found. Copy .env.example to .env and set ANTHROPIC_API_KEY.")
        raise
    print()

    result = res.answer
    if result.sources:
        print("\nSources:")
        for n, h in result.sources:
            print(f"  [{n}] {h.location}")
    unused = len(result.hits) - len(result.cited)
    if result.hits and unused:
        print(f"  ({unused} of {len(result.hits)} retrieved chunks not cited)")

    if result.model:
        line = (f"\n{result.model} · {result.input_tokens:,} in / {result.output_tokens:,} out tokens"
                f" · {res.total_ms / 1000:.1f}s")
        if res.cost_usd is not None:
            line += f" · ~${res.cost_usd:.4f}"
        print(line)


if __name__ == "__main__":
    main()
