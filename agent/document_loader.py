"""
document_loader.py – Load plain text, PDF, DOCX, and raw URLs into
a unified list of SourceDocument objects.
"""
from __future__ import annotations

import re
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import List


@dataclass
class SourceDocument:
    """A single source with its raw text and metadata."""

    source_id: str          # short human-readable ID, e.g. "doc-1" or "web-3"
    title: str              # display title
    origin: str             # file path or URL
    text: str               # full extracted text
    doc_type: str = "text"  # "text" | "pdf" | "docx" | "web"
    metadata: dict = field(default_factory=dict)

    def __repr__(self) -> str:  # noqa: D105
        snippet = textwrap.shorten(self.text, width=80)
        return f"<SourceDocument id={self.source_id!r} title={self.title!r} snippet={snippet!r}>"


# ── Loaders ─────────────────────────────────────────────────────────────────

def _load_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _load_pdf(path: Path) -> str:
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(str(path))
        return "\n".join(page.get_text() for page in doc)
    except ImportError:
        raise ImportError("Install PyMuPDF to load PDF files: pip install PyMuPDF")


def _load_docx(path: Path) -> str:
    try:
        import docx2txt
        return docx2txt.process(str(path))
    except ImportError:
        raise ImportError("Install docx2txt to load DOCX files: pip install docx2txt")


def _load_url(url: str) -> str:
    import requests
    from bs4 import BeautifulSoup

    headers = {"User-Agent": "ResearchAgent/1.0"}
    resp = requests.get(url, headers=headers, timeout=15)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    # Remove nav / footer noise
    for tag in soup(["nav", "footer", "script", "style", "header", "aside"]):
        tag.decompose()
    return soup.get_text(separator="\n", strip=True)


# ── Public API ───────────────────────────────────────────────────────────────

def load_file(path: str | Path, source_id: str | None = None) -> SourceDocument:
    """Load a single file (txt / pdf / docx) into a SourceDocument."""
    p = Path(path)
    sid = source_id or p.stem
    ext = p.suffix.lower()

    if ext == ".pdf":
        text = _load_pdf(p)
        doc_type = "pdf"
    elif ext in (".docx", ".doc"):
        text = _load_docx(p)
        doc_type = "docx"
    else:
        text = _load_text(p)
        doc_type = "text"

    return SourceDocument(
        source_id=sid,
        title=p.name,
        origin=str(p),
        text=text,
        doc_type=doc_type,
    )


def load_url(url: str, source_id: str | None = None) -> SourceDocument:
    """Fetch a URL and return its text as a SourceDocument."""
    sid = source_id or re.sub(r"https?://", "", url)[:40]
    text = _load_url(url)
    return SourceDocument(
        source_id=sid,
        title=url,
        origin=url,
        text=text,
        doc_type="web",
    )


def load_text(text: str, title: str = "inline", source_id: str | None = None) -> SourceDocument:
    """Wrap a raw string as a SourceDocument (useful for tests / inline data)."""
    sid = source_id or "inline"
    return SourceDocument(
        source_id=sid,
        title=title,
        origin="inline",
        text=text,
        doc_type="text",
    )


def load_sources(sources: List[str | Path]) -> List[SourceDocument]:
    """
    Convenience: accept a mixed list of file paths and URLs.
    Returns a list of SourceDocuments with auto-generated IDs.
    """
    docs: List[SourceDocument] = []
    for idx, src in enumerate(sources, start=1):
        sid = f"src-{idx}"
        s = str(src)
        if s.startswith("http://") or s.startswith("https://"):
            docs.append(load_url(s, source_id=sid))
        else:
            docs.append(load_file(s, source_id=sid))
    return docs
