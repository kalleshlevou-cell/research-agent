"""
Tests for the synthesizer module using a mock LLM so no API key is needed.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from unittest.mock import patch

from agent.document_loader import load_text
from agent.chunker import chunk_documents
from agent.retriever import VectorIndex
from agent.synthesizer import synthesize


MOCK_ANSWER = (
    "The Eiffel Tower is in Paris [src-1]. "
    "It was completed in 1889 [src-1].\n\n"
    "## References\n- [src-1] eiffel.txt"
)

MOCK_INSUFFICIENT = (
    "INSUFFICIENT CONTEXT: The provided sources do not contain information "
    "about the population of Tokyo."
)


def _get_retrieved():
    doc = load_text(
        "The Eiffel Tower is located in Paris, France. It was built in 1889.",
        title="eiffel.txt",
        source_id="src-1",
    )
    chunks = chunk_documents([doc], chunk_size=200, overlap=0)
    index = VectorIndex(chunks)
    return index.search("Where is the Eiffel Tower?", top_k=3)


def test_cited_answer_structure():
    retrieved = _get_retrieved()
    with patch("agent.synthesizer.chat", return_value=MOCK_ANSWER):
        result = synthesize("Where is the Eiffel Tower?", retrieved)

    assert result.question == "Where is the Eiffel Tower?"
    assert "Paris" in result.answer
    assert "src-1" in result.citations
    assert result.sufficient is True
    assert len(result.sources_used) >= 1
    assert result.sources_used[0]["source_id"] == "src-1"


def test_insufficient_context_flagged():
    retrieved = _get_retrieved()
    with patch("agent.synthesizer.chat", return_value=MOCK_INSUFFICIENT):
        result = synthesize("What is the population of Tokyo?", retrieved)

    assert result.sufficient is False
    assert "INSUFFICIENT CONTEXT" in result.answer


def test_no_retrieved_chunks():
    result = synthesize("Any question?", [])
    assert result.sufficient is False
    assert len(result.citations) == 0
