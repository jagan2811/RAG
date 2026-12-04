"""Ingest documents from data/raw into the vector DB.

    python -m src.ingest              # add new/changed files, drop deleted ones
    python -m src.ingest --rebuild    # wipe the DB and re-ingest everything
    python -m src.ingest --stats      # show what's in the DB
    python -m src.ingest --show 3     # print 3 sample chunks (add --source NAME to pick a file)

Re-running is cheap: each file's SHA-256 is stored with its chunks, so
unchanged files are skipped.
"""

import argparse
import hashlib
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

from . import embeddings
from .chunking import chunk_pages
from .config import settings
from .loaders import SUPPORTED_EXTENSIONS, load_document
from .vectorstore import bump_ingest_version, get_collection

ADD_BATCH = 1000


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def find_files(root: Path) -> list[Path]:
    return sorted(
        p
        for p in root.rglob("*")
        if p.is_file()
        and p.suffix.lower() in SUPPORTED_EXTENSIONS
        and not any(part.startswith(".") for part in p.relative_to(root).parts)
    )


def source_name(path: Path) -> str:
    return path.relative_to(settings.raw_dir).as_posix()


def stored_hashes(collection) -> dict[str, str]:
    result = collection.get(include=["metadatas"])
    return {m["source"]: m["file_hash"] for m in result["metadatas"]}


def ingest_file(collection, path: Path, digest: str, chunk_size: int) -> int:
    source = source_name(path)
    pages = load_document(path)
    if not pages:
        print(f"  ! {source}: no extractable text (scanned PDF? needs OCR) - skipped")
        return 0

    chunks = chunk_pages(
        pages,
        count_tokens=embeddings.count_tokens,
        split_tokens=embeddings.split_by_tokens,
        chunk_size=chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    vectors = embeddings.embed_documents([c.text for c in chunks], show_progress=len(chunks) > 64)

    ids, metadatas = [], []
    for i, c in enumerate(chunks):
        ids.append(f"{source}::{i:05d}")
        meta = {
            "source": source,
            "file_hash": digest,
            "file_type": path.suffix.lower().lstrip("."),
            "chunk_index": i,
            "section": c.section,
            "tokens": c.tokens,
        }
        if c.page_start is not None:  # Chroma doesn't accept None values
            meta["page_start"] = c.page_start
            meta["page_end"] = c.page_end
        metadatas.append(meta)

    collection.delete(where={"source": source})  # drop any old version first
    for s in range(0, len(ids), ADD_BATCH):
        e = s + ADD_BATCH
        collection.add(
            ids=ids[s:e],
            embeddings=vectors[s:e],
            documents=[c.text for c in chunks[s:e]],
            metadatas=metadatas[s:e],
        )
    return len(chunks)


def run_ingest(rebuild: bool) -> None:
    if not settings.raw_dir.exists():
        raise SystemExit(f"Document folder not found: {settings.raw_dir}")

    collection = get_collection(reset=rebuild)
    files = find_files(settings.raw_dir)
    if not files:
        print(f"No {', '.join(sorted(SUPPORTED_EXTENSIONS))} files found in {settings.raw_dir}")

    chunk_size = min(settings.chunk_size, embeddings.max_tokens())
    if chunk_size < settings.chunk_size:
        print(f"Note: CHUNK_SIZE lowered to {chunk_size}, the embedding model's limit.")

    existing = stored_hashes(collection)
    on_disk = {source_name(p) for p in files}
    added = updated = skipped = failed = total_chunks = 0
    started = time.time()

    for path in files:
        source = source_name(path)
        digest = file_hash(path)
        if existing.get(source) == digest:
            skipped += 1
            continue
        try:
            n = ingest_file(collection, path, digest, chunk_size)
        except Exception as exc:  # keep going; one bad file shouldn't stop the run
            failed += 1
            print(f"  x {source}: {type(exc).__name__}: {exc}")
            continue
        total_chunks += n
        if source in existing:
            updated += 1
            print(f"  ~ {source}: re-ingested, {n} chunks")
        else:
            added += 1
            print(f"  + {source}: {n} chunks")

    removed = sorted(set(existing) - on_disk)
    for source in removed:
        collection.delete(where={"source": source})
        print(f"  - {source}: removed (file no longer exists)")

    if added or updated or removed:
        bump_ingest_version(collection)  # tells running processes to rebuild their keyword index

    print(
        f"\nDone in {time.time() - started:.1f}s: {added} added, {updated} updated, "
        f"{skipped} unchanged, {len(removed)} removed, {failed} failed. "
        f"{total_chunks} new chunks; {collection.count()} chunks in DB."
    )


def show_stats() -> None:
    collection = get_collection()
    metas = collection.get(include=["metadatas"])["metadatas"]
    if not metas:
        print("The vector DB is empty. Run: python -m src.ingest")
        return
    per_source: dict[str, list[int]] = defaultdict(list)
    for m in metas:
        per_source[m["source"]].append(m["tokens"])
    print(f"{len(metas)} chunks from {len(per_source)} files "
          f"(embedding model: {settings.embedding_model})\n")
    print(f"{'chunks':>6}  {'avg tok':>7}  {'min':>4}  {'max':>4}  source")
    for source, toks in sorted(per_source.items()):
        print(f"{len(toks):>6}  {sum(toks) / len(toks):>7.0f}  {min(toks):>4}  {max(toks):>4}  {source}")


def show_chunks(n: int, source: str | None) -> None:
    collection = get_collection()
    where = {"source": source} if source else None
    result = collection.get(where=where, include=["documents", "metadatas"])
    rows = list(zip(result["ids"], result["documents"], result["metadatas"]))
    if not rows:
        print("No chunks found.")
        return
    for cid, doc, meta in sorted(random.sample(rows, min(n, len(rows)))):
        pages = f"p.{meta['page_start']}-{meta['page_end']}" if "page_start" in meta else "-"
        print(f"=== {cid} | {pages} | section: {meta['section'] or '-'} | {meta['tokens']} tokens")
        print(doc)
        print()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rebuild", action="store_true", help="wipe the DB and re-ingest everything")
    parser.add_argument("--stats", action="store_true", help="show chunk counts per file")
    parser.add_argument("--show", type=int, metavar="N", help="print N random chunks")
    parser.add_argument("--source", help="with --show: only chunks from this file")
    args = parser.parse_args()

    if args.stats:
        show_stats()
    elif args.show:
        show_chunks(args.show, args.source)
    else:
        run_ingest(rebuild=args.rebuild)


if __name__ == "__main__":
    main()
