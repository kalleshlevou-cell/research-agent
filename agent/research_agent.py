"""
research_agent.py – Top-level orchestration.

ResearchAgent ties together:
  1. Document loading   (document_loader)
  2. Web search         (searcher)
  3. Chunking           (chunker)
  4. Vector retrieval   (retriever)
  5. LLM synthesis      (synthesizer)
"""
from __future__ import annotations

from typing import List

from .chunker import chunk_documents
from .document_loader import SourceDocument, load_sources
from .retriever import VectorIndex
from .searcher import web_search
from .synthesizer import CitedAnswer, synthesize
from . import config


class ResearchAgent:
    """
    A retrieval-augmented research agent that answers questions with citations.

    Usage
    -----
    agent = ResearchAgent()
    agent.add_sources(["report.pdf", "https://example.com/article"])
    answer = agent.ask("What are the main findings?")
    print(answer.answer)
    """

    def __init__(
        self,
        sources: List[str] | None = None,
        search_enabled: bool | None = None,
    ) -> None:
        self._docs: List[SourceDocument] = []
        self._index: VectorIndex | None = None
        self._search_enabled = (
            search_enabled if search_enabled is not None else config.SEARCH_ENABLED
        )

        if sources:
            self.add_sources(sources)

    # ── Source management ────────────────────────────────────────────────────

    def add_sources(self, sources: List[str]) -> "ResearchAgent":
        """Load files / URLs and append to the document store."""
        new_docs = load_sources(sources)
        self._docs.extend(new_docs)
        self._index = None  # invalidate index
        return self

    def add_document(self, doc: SourceDocument) -> "ResearchAgent":
        """Add a pre-built SourceDocument directly."""
        self._docs.append(doc)
        self._index = None
        return self

    def clear_sources(self) -> "ResearchAgent":
        """Remove all loaded documents."""
        self._docs = []
        self._index = None
        return self

    @property
    def source_count(self) -> int:
        return len(self._docs)

    # ── Index build ──────────────────────────────────────────────────────────

    def _build_index(self, extra_docs: List[SourceDocument] | None = None) -> VectorIndex:
        """(Re-)build the FAISS / TF-IDF index."""
        docs = list(self._docs)
        if extra_docs:
            docs = docs + extra_docs
        chunks = chunk_documents(docs)
        return VectorIndex(chunks)

    # ── Ask ──────────────────────────────────────────────────────────────────

    def ask(
        self,
        question: str,
        top_k: int | None = None,
        search_query: str | None = None,
    ) -> CitedAnswer:
        """
        Answer a question.

        Parameters
        ----------
        question     : The research question.
        top_k        : Override the number of chunks to retrieve.
        search_query : Override the web-search query (defaults to `question`).
        """
        k = top_k or config.TOP_K
        extra_docs: List[SourceDocument] = []

        # Step 1 – optionally search the web
        if self._search_enabled:
            q = search_query or question
            try:
                extra_docs = web_search(q)
            except Exception as exc:
                # Non-fatal: continue with loaded docs only
                print(f"[warning] Web search failed: {exc}")

        # Step 2 – build (or reuse) the vector index
        if self._index is None or extra_docs:
            index = self._build_index(extra_docs or None)
        else:
            index = self._index

        # Step 3 – retrieve relevant chunks
        retrieved = index.search(question, top_k=k)

        # Step 4 – synthesise a cited answer
        return synthesize(question, retrieved)
