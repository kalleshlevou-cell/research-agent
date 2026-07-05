"""Tests for document_loader – no API key needed."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pathlib import Path
from agent.document_loader import load_text, load_file, load_sources


SAMPLE_DIR = Path(__file__).parent.parent / "sample_data"


def test_load_text_inline():
    doc = load_text("Hello World", title="greeting", source_id="g1")
    assert doc.text == "Hello World"
    assert doc.source_id == "g1"
    assert doc.title == "greeting"
    assert doc.doc_type == "text"


def test_load_text_file():
    path = SAMPLE_DIR / "climate_report.txt"
    doc = load_file(path, source_id="climate")
    assert doc.source_id == "climate"
    assert len(doc.text) > 100
    assert "temperature" in doc.text.lower()


def test_load_sources_mixed():
    paths = [
        str(SAMPLE_DIR / "climate_report.txt"),
        str(SAMPLE_DIR / "ai_progress.txt"),
    ]
    docs = load_sources(paths)
    assert len(docs) == 2
    assert docs[0].source_id == "src-1"
    assert docs[1].source_id == "src-2"


def test_load_all_sample_files():
    for fname in ["climate_report.txt", "ai_progress.txt", "space_exploration.txt"]:
        doc = load_file(SAMPLE_DIR / fname)
        assert len(doc.text) > 200, f"{fname} appears to be empty"
