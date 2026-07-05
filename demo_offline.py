#!/usr/bin/env python
"""
demo_offline.py – Full interactive Research Agent WITHOUT an API key.

Usage:
    python demo_offline.py                          # interactive mode (type questions)
    python demo_offline.py -q "Your question"       # single question
    python demo_offline.py --sources myfile.txt -q "What is X?"  # custom source
"""
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table

from agent.document_loader import load_sources, load_text
from agent.chunker import chunk_documents
from agent.retriever import VectorIndex

console = Console()

DEFAULT_SOURCES = [
    "sample_data/climate_report.txt",
    "sample_data/ai_progress.txt",
    "sample_data/space_exploration.txt",
    "sample_data/renewable_energy.txt",
    "sample_data/quantum_computing.txt",
    "sample_data/marine_biology.txt",
    "sample_data/electric_vehicles.txt",
    "sample_data/genomics.txt",
]


import re

def extractive_answer(question: str, chunks_with_scores) -> dict:
    """Extract and rank the most relevant sentences from retrieved chunks."""
    if not chunks_with_scores:
        return {
            "answer": "INSUFFICIENT CONTEXT: No source documents found.",
            "citations": [],
            "sufficient": False,
            "sources_used": [],
        }

    # Extract meaningful keywords for ranking
    stop_words = {"what", "is", "the", "how", "a", "an", "and", "of", "to", "in", "for", "with", "on", "at", "by", "from", "are", "was", "were"}
    query_words = [w for w in question.lower().split() if w not in stop_words and len(w) > 2]
    if not query_words:
        query_words = question.lower().split()

    candidates = []
    seen_texts = set()
    seen_sources = {}

    for chunk, chunk_score in chunks_with_scores[:8]:
        # Split into clean sentences
        text = chunk.text.replace("\n", " ").strip()
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        for sent in sentences:
            sent = sent.strip()
            # Basic quality filters: skip short fragments, headers, and sentences that don't start with a Capital
            if len(sent) < 35 or not sent[0].isupper() or "#" in sent or "SOURCE:" in sent or "TITLE:" in sent:
                continue
            
            # Skip if we already have this sentence (case-insensitive)
            if sent.lower() in seen_texts:
                continue
            
            # Calculate match score based on keyword presence
            matches = sum(1 for w in query_words if w in sent.lower())
            if matches == 0:
                continue

            # Weight by keyword density and original chunk relevance
            density = matches / len(sent.split())
            final_score = density + (chunk_score * 3)

            candidates.append({
                "text": sent,
                "source_id": chunk.source_id,
                "score": final_score,
                "title": chunk.title,
                "origin": chunk.origin
            })
            seen_texts.add(sent.lower())

    # Sort by relevance and take top 6
    candidates.sort(key=lambda x: x["score"], reverse=True)
    top_results = candidates[:6]

    if not top_results:
        return {
            "answer": "INSUFFICIENT CONTEXT: No relevant phrases found matching your keywords.",
            "citations": [],
            "sufficient": False,
            "sources_used": [],
        }

    # Format the final answer
    lines = []
    for item in top_results:
        # Ensure punctuation
        text = item["text"]
        if not any(text.endswith(p) for p in ".!?"):
            text += "."
        lines.append(f"- {text} **[{item['source_id']}]**")
        
        # Track metadata for citations
        if item["source_id"] not in seen_sources:
            seen_sources[item["source_id"]] = {
                "source_id": item["source_id"],
                "title": item["title"],
                "origin": item["origin"]
            }

    return {
        "answer": "\n".join(lines),
        "citations": list(seen_sources.keys()),
        "sufficient": True,
        "sources_used": list(seen_sources.values()),
    }


def print_result(question: str, result: dict) -> None:
    console.print(f"\n[bold white]Q:[/bold white] {question}")
    console.print(f"[bold white]A:[/bold white]")
    console.print(Markdown(result["answer"]))


def run(index: VectorIndex, question: str) -> None:
    retrieved = index.search(question, top_k=5)
    result = extractive_answer(question, retrieved)
    print_result(question, result)


def main():
    parser = argparse.ArgumentParser(description="Research Agent – offline demo")
    parser.add_argument("--sources", nargs="*", default=DEFAULT_SOURCES,
                        help="File paths or URLs to use as sources")
    parser.add_argument("-q", "--question", default="",
                        help="Single question (non-interactive)")
    args = parser.parse_args()

    # ── Build index ──────────────────────────────────────────────────────────
    docs = load_sources(args.sources)
    chunks = chunk_documents(docs, chunk_size=600, overlap=80)
    index = VectorIndex(chunks)

    # ── Single question mode ─────────────────────────────────────────────────
    if args.question:
        run(index, args.question)
        return

    # ── Interactive REPL ─────────────────────────────────────────────────────

    while True:
        try:
            user_input = input("\nAsk a question (or 'exit'): ").strip()
        except KeyboardInterrupt:
            console.print("\n[yellow]Type 'exit' to quit.[/yellow]")
            continue
        except EOFError:
            # piped input finished – just keep the prompt alive
            try:
                user_input = input("\nYour question: ").strip()
            except (EOFError, KeyboardInterrupt):
                console.print("\n[yellow]Type 'exit' to quit.[/yellow]")
                continue

        if not user_input:
            continue

        if user_input.lower() in ("exit", "quit"):
            console.print("[dim]Goodbye![/dim]")
            break

        if user_input.lower() == "sources":
            console.print(f"[cyan]{len(docs)}[/cyan] document(s) loaded:")
            for d in docs:
                console.print(f"  • [dim]{d.source_id}[/dim] {d.title}")
            continue

        if user_input.lower().startswith("add "):
            src = user_input[4:].strip()
            new_docs = load_sources([src])
            docs.extend(new_docs)
            new_chunks = chunk_documents(new_docs, chunk_size=600, overlap=80)
            chunks.extend(new_chunks)
            index = VectorIndex(chunks)
            console.print(f"[green]✓ Added:[/green] {src} ({len(new_chunks)} chunks)")
            continue

        run(index, user_input)


if __name__ == "__main__":
    main()
