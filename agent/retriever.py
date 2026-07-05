"""
retriever.py – Vector-based retrieval using OpenAI embeddings + FAISS.

Falls back to simple TF-IDF keyword overlap when OpenAI is unavailable,
so the agent still works even without an API key during testing.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import List, Tuple

from .chunker import Chunk
from . import config


# ── Embedding helpers ────────────────────────────────────────────────────────

def _openai_embeddings(texts: List[str]) -> List[List[float]]:
    """Batch-embed texts via OpenAI's text-embedding-3-small model."""
    import openai
    client = openai.OpenAI(api_key=config.OPENAI_API_KEY)
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=texts,
    )
    return [item.embedding for item in response.data]


def _tfidf_score(query: str, text: str) -> float:
    """Lightweight TF-IDF-like cosine similarity (no external deps)."""
    def tokenize(s: str) -> List[str]:
        return re.findall(r"\b\w+\b", s.lower())

    q_tokens = tokenize(query)
    d_tokens = tokenize(text)
    if not q_tokens or not d_tokens:
        return 0.0

    q_freq = Counter(q_tokens)
    d_freq = Counter(d_tokens)
    vocab = set(q_freq) | set(d_freq)

    dot = sum(q_freq[t] * d_freq[t] for t in vocab)
    norm_q = math.sqrt(sum(v ** 2 for v in q_freq.values()))
    norm_d = math.sqrt(sum(v ** 2 for v in d_freq.values()))
    if norm_q == 0 or norm_d == 0:
        return 0.0
    return dot / (norm_q * norm_d)


# ── FAISS index wrapper ──────────────────────────────────────────────────────

class VectorIndex:
    """
    Wraps a FAISS flat-L2 index.  Falls back to in-memory TF-IDF if FAISS
    or OpenAI is not available.
    """

    def __init__(self, chunks: List[Chunk]) -> None:
        self.chunks = chunks
        self._use_faiss = False
        self._index = None
        self._embeddings: List[List[float]] = []

        if not chunks:
            return

        # Try to build a FAISS index with OpenAI embeddings
        if config.OPENAI_API_KEY:
            try:
                import faiss
                import numpy as np

                texts = [c.text for c in chunks]
                self._embeddings = _openai_embeddings(texts)
                dim = len(self._embeddings[0])
                index = faiss.IndexFlatL2(dim)
                matrix = np.array(self._embeddings, dtype="float32")
                faiss.normalize_L2(matrix)
                index.add(matrix)
                self._index = index
                self._use_faiss = True
            except Exception:
                # Gracefully degrade
                self._use_faiss = False

    def search(self, query: str, top_k: int | None = None) -> List[Tuple[Chunk, float]]:
        k = top_k or config.TOP_K

        if self._use_faiss:
            return self._faiss_search(query, k)
        return self._tfidf_search(query, k)

    def _faiss_search(self, query: str, k: int) -> List[Tuple[Chunk, float]]:
        import faiss
        import numpy as np

        q_emb = _openai_embeddings([query])[0]
        q_vec = np.array([q_emb], dtype="float32")
        faiss.normalize_L2(q_vec)

        distances, indices = self._index.search(q_vec, min(k, len(self.chunks)))
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0:
                continue
            # FAISS L2 on normalised vectors: score = 2 - distance (higher = better)
            score = float(2.0 - dist)
            results.append((self.chunks[idx], score))
        return results

    def _tfidf_search(self, query: str, k: int) -> List[Tuple[Chunk, float]]:
        scored = [
            (chunk, _tfidf_score(query, chunk.text))
            for chunk in self.chunks
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]
