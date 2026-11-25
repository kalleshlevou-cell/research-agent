"""
chunker.py – Split SourceDocuments into overlapping text chunks that keep
track of their origin so citations remain accurate.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

from .document_loader import SourceDocument
from . import config


@dataclass
class Chunk:
    """A piece of text from a source document."""

    chunk_id: str          # e.g. "src-1::chunk-3"
    source_id: str         # back-reference to the SourceDocument
    title: str             # document title (for display)
    origin: str            # file path or URL
    text: str              # the chunk text
    chunk_index: int       # 0-based index within the document


def chunk_document(doc: SourceDocument,
                   chunk_size: int | None = None,
                   overlap: int | None = None) -> List[Chunk]:
    """
    Split a SourceDocument into overlapping character-based chunks.

    We use a simple sliding-window approach rather than a heavy dependency
    so the project has minimal requirements.
    """
    size = chunk_size or config.CHUNK_SIZE
    lap = overlap if overlap is not None else config.CHUNK_OVERLAP

    text = doc.text.strip()
    if not text:
        return []

    chunks: List[Chunk] = []
    start = 0
    idx = 0

    while start < len(text):
        is_final = len(text[start:]) <= size
        if is_final:
            snippet = text[start:]
            end = len(text)
        else:
            end = start + size
            # Look back for the nearest whitespace to avoid splitting words
            last_space = text.rfind(' ', start, end)
            if last_space != -1 and last_space > start:
                end = last_space
            snippet = text[start:end]

        # Avoid tiny trailing fragments (< 50 chars) by merging into previous
        if len(snippet) < 50 and chunks:
            chunks[-1].text += snippet
            break

        chunks.append(
            Chunk(
                chunk_id=f"{doc.source_id}::chunk-{idx}",
                source_id=doc.source_id,
                title=doc.title,
                origin=doc.origin,
                text=snippet,
                chunk_index=idx,
            )
        )
        idx += 1

        # If this was the last chunk, stop — don't advance into overlap territory
        if is_final:
            break

        # Advance by the actual amount consumed minus overlap
        start = max(start + 1, end - lap)

    return chunks


def chunk_documents(docs: List[SourceDocument],
                    chunk_size: int | None = None,
                    overlap: int | None = None) -> List[Chunk]:
    """Chunk a list of SourceDocuments."""
    all_chunks: List[Chunk] = []
    for doc in docs:
        all_chunks.extend(chunk_document(doc, chunk_size, overlap))
    return all_chunks
