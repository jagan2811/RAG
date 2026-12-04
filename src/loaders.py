"""Load documents into a list of pages, and clean their text.

Every loader returns a list of Page objects so the rest of the pipeline
doesn't care about file formats. TXT/MD files are a single "page" (page=None).
"""

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


@dataclass
class Page:
    text: str
    page: int | None  # 1-based page number for PDFs, None otherwise


def load_document(path: Path) -> list[Page]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        pages = _load_pdf(path)
    elif ext in {".txt", ".md"}:
        pages = [Page(text=path.read_text(encoding="utf-8", errors="replace"), page=None)]
    else:
        raise ValueError(f"Unsupported file type: {path.suffix}")

    pages = [Page(text=clean_text(p.text), page=p.page) for p in pages]
    return [p for p in pages if p.text.strip()]


def _load_pdf(path: Path) -> list[Page]:
    reader = PdfReader(path)
    raw = [(page.extract_text() or "") for page in reader.pages]
    raw = _strip_repeated_lines(raw)
    return [Page(text=t, page=i + 1) for i, t in enumerate(raw)]


def _strip_repeated_lines(pages: list[str], edge_lines: int = 2) -> list[str]:
    """Remove headers/footers: lines near the top/bottom that repeat on most pages.

    Digits are normalised so "Page 3 of 10" and "Page 4 of 10" count as the same line.
    """
    if len(pages) < 3:
        return pages

    def key(line: str) -> str:
        return re.sub(r"\d+", "#", line.strip().lower())

    counts: Counter[str] = Counter()
    for text in pages:
        lines = [l for l in text.splitlines() if l.strip()]
        edges = lines[:edge_lines] + lines[-edge_lines:]
        counts.update({key(l) for l in edges})

    threshold = max(3, int(len(pages) * 0.5))
    repeated = {k for k, n in counts.items() if n >= threshold and k}

    cleaned = []
    for text in pages:
        lines = text.splitlines()
        cleaned.append("\n".join(l for l in lines if key(l) not in repeated))
    return cleaned


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # re-join hyphenated line breaks
    text = re.sub(r"[ \t]+", " ", text)  # collapse runs of spaces
    text = re.sub(r" *\n *", "\n", text)  # trim spaces around newlines
    text = re.sub(r"\n{3,}", "\n\n", text)  # at most one blank line
    return text.strip()
