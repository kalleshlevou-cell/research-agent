"""
searcher.py – Web search via DuckDuckGo (no API key required).

Returns a list of SourceDocuments built from search result snippets
and, optionally, from fetching the full page content of the top results.
"""
from __future__ import annotations

from typing import List

from .document_loader import SourceDocument, load_url
from . import config


def web_search(query: str, max_results: int = 5) -> List[SourceDocument]:
    """
    Run a DuckDuckGo text search and return results as SourceDocuments.

    Each result is first returned as a snippet-only document.
    We then attempt to fetch the full page for the top 3 results so the
    retriever has richer content to work with.
    """
    if not config.SEARCH_ENABLED:
        return []

    try:
        from duckduckgo_search import DDGS
    except ImportError:
        raise ImportError(
            "Install duckduckgo-search: pip install duckduckgo-search"
        )

    docs: List[SourceDocument] = []

    with DDGS() as ddgs:
        results = list(ddgs.text(query, max_results=max_results))

    for idx, r in enumerate(results, start=1):
        sid = f"web-{idx}"
        title = r.get("title", sid)
        body = r.get("body", "")
        href = r.get("href", "")

        # Try to fetch full page; fall back to snippet on error
        full_text = body
        if href and idx <= 3:
            try:
                doc = load_url(href, source_id=sid)
                full_text = doc.text or body
            except Exception:
                full_text = body

        docs.append(
            SourceDocument(
                source_id=sid,
                title=title,
                origin=href or f"search-result-{idx}",
                text=full_text,
                doc_type="web",
                metadata={"search_query": query, "snippet": body},
            )
        )

    return docs
