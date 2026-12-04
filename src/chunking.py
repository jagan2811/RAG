"""Split pages into overlapping, structure-aware chunks.

Strategy:
1. Break each page into paragraphs (blank-line separated). Markdown headings
   start a new section and are tracked as `section` metadata.
2. Paragraphs are split into sentences (the packing unit, so overlap can be
   fine-grained); sentences longer than the chunk size are split by tokens.
3. Pack sentences into chunks of up to `chunk_size` tokens, keeping paragraph
   breaks. A new heading always starts a new chunk. Consecutive chunks share
   ~`chunk_overlap` tokens of trailing sentences.

Token counts come from the embedding model's own tokenizer, so a chunk never
exceeds what the embedding model can read.
"""

import re
from dataclasses import dataclass
from typing import Callable

from .loaders import Page

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


@dataclass
class Unit:
    text: str
    tokens: int
    page: int | None
    section: str
    para_id: int
    starts_section: bool = False


@dataclass
class Chunk:
    text: str
    page_start: int | None
    page_end: int | None
    section: str
    tokens: int


def chunk_pages(
    pages: list[Page],
    count_tokens: Callable[[str], int],
    split_tokens: Callable[[str, int], list[str]],
    chunk_size: int,
    chunk_overlap: int,
) -> list[Chunk]:
    units = _to_units(pages, count_tokens, split_tokens, chunk_size)
    return _pack(units, chunk_size, chunk_overlap)


def _to_units(pages, count_tokens, split_tokens, chunk_size) -> list[Unit]:
    units: list[Unit] = []
    section = ""
    para_id = 0
    for page in pages:
        for para in re.split(r"\n\s*\n", page.text):
            para = para.strip()
            if not para:
                continue
            para_id += 1

            starts_section = False
            m = HEADING_RE.match(para.splitlines()[0])
            if m:
                section = m.group(2).strip()
                starts_section = True

            first = True
            for sent in SENTENCE_RE.split(para):
                sent = sent.strip()
                if not sent:
                    continue
                n = count_tokens(sent)
                pieces = [sent] if n <= chunk_size else split_tokens(sent, chunk_size)
                for piece in pieces:
                    tokens = n if len(pieces) == 1 else count_tokens(piece)
                    units.append(Unit(piece, tokens, page.page, section, para_id, starts_section and first))
                    first = False
    return units


def _join(units: list[Unit]) -> str:
    """Sentences of one paragraph join with a space; paragraphs with a blank line."""
    out = []
    for i, u in enumerate(units):
        if i:
            out.append(" " if u.para_id == units[i - 1].para_id else "\n\n")
        out.append(u.text)
    return "".join(out)


def _pack(units: list[Unit], chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    current: list[Unit] = []
    size = 0

    def flush():
        if current:
            chunks.append(
                Chunk(
                    text=_join(current),
                    page_start=current[0].page,
                    page_end=current[-1].page,
                    section=current[-1].section or current[0].section,
                    tokens=sum(u.tokens for u in current),
                )
            )

    for unit in units:
        if current and (unit.starts_section or size + unit.tokens > chunk_size):
            flush()
            # Carry trailing units forward as overlap (not across a new section).
            carry: list[Unit] = []
            if not unit.starts_section:
                carry_size = 0
                for prev in reversed(current):
                    if carry_size + prev.tokens > chunk_overlap:
                        break
                    carry.insert(0, prev)
                    carry_size += prev.tokens
                # Make sure the overlap plus the new unit still fits.
                while carry and sum(u.tokens for u in carry) + unit.tokens > chunk_size:
                    carry.pop(0)
            current = carry
            size = sum(u.tokens for u in current)
        current.append(unit)
        size += unit.tokens

    flush()
    return chunks
