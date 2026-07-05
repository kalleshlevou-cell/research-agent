"""Tests for the TF-IDF fallback retriever – no API key needed."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent.document_loader import load_text
from agent.chunker import chunk_documents
from agent.retriever import VectorIndex


def _build_index():
    docs = [
        load_text(
            "The Eiffel Tower is located in Paris, France. It was built in 1889.",
            title="eiffel.txt",
            source_id="d1",
        ),
        load_text(
            "Photosynthesis is the process by which plants convert sunlight into glucose.",
            title="biology.txt",
            source_id="d2",
        ),
        load_text(
            "Python is a high-level programming language known for readability.",
            title="python.txt",
            source_id="d3",
        ),
    ]
    chunks = chunk_documents(docs, chunk_size=200, overlap=20)
    return VectorIndex(chunks)


def test_retriever_returns_results():
    index = _build_index()
    results = index.search("Where is the Eiffel Tower?", top_k=2)
    assert len(results) == 2
    chunks, scores = zip(*results)
    assert all(s >= 0 for s in scores)


def test_retriever_top_result_is_relevant():
    index = _build_index()
    results = index.search("photosynthesis plants sunlight", top_k=1)
    assert len(results) == 1
    top_chunk, _ = results[0]
    assert "d2" == top_chunk.source_id


def test_retriever_handles_empty_index():
    index = VectorIndex([])
    results = index.search("anything", top_k=5)
    assert results == []


def test_retriever_top_k_respected():
    index = _build_index()
    results = index.search("language programming", top_k=2)
    assert len(results) <= 2
