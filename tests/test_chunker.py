"""Tests for the chunker module – no API key needed."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent.document_loader import load_text
from agent.chunker import chunk_document, chunk_documents


def test_basic_chunking():
    doc = load_text("A" * 2000, title="test", source_id="t1")
    chunks = chunk_document(doc, chunk_size=500, overlap=50)
    assert len(chunks) >= 3
    for c in chunks:
        assert c.source_id == "t1"
        assert len(c.text) > 0


def test_short_doc_single_chunk():
    doc = load_text("Hello world", title="short", source_id="s1")
    chunks = chunk_document(doc, chunk_size=500, overlap=50)
    assert len(chunks) == 1
    assert chunks[0].text == "Hello world"


def test_chunk_ids_are_unique():
    doc1 = load_text("A" * 1000, title="d1", source_id="d1")
    doc2 = load_text("B" * 1000, title="d2", source_id="d2")
    chunks = chunk_documents([doc1, doc2], chunk_size=300, overlap=30)
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids)), "chunk_ids must be unique"


def test_empty_doc_returns_no_chunks():
    doc = load_text("", title="empty", source_id="e1")
    chunks = chunk_document(doc)
    assert chunks == []


def test_overlap_creates_content_continuity():
    text = " ".join([f"word{i}" for i in range(200)])
    doc = load_text(text, title="overlap-test", source_id="o1")
    chunks = chunk_document(doc, chunk_size=100, overlap=20)
    # Each chunk except the last should have content that appears in the next
    for i in range(len(chunks) - 1):
        # The end of chunk i should overlap with the start of chunk i+1
        end_of_i = chunks[i].text[-20:]
        start_of_next = chunks[i + 1].text[:40]
        # At least some characters should be shared
        assert any(c in start_of_next for c in end_of_i.split())
