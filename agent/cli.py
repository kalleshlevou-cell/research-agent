"""
cli.py – Rich terminal interface for the Research Agent.

Run:
    python -m agent.cli
    python -m agent.cli --sources doc.pdf https://example.com --question "What is X?"
    python -m agent.cli --batch questions.txt --sources doc.pdf
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich import print as rprint
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from . import config
from .research_agent import ResearchAgent


console = Console()


# ── Formatting helpers ───────────────────────────────────────────────────────

def _print_answer(answer, question_num: int | None = None) -> None:
    console.print(f"[bold white]A:[/bold white]")
    console.print(Markdown(answer.answer))
    console.print()


# ── Interactive REPL ─────────────────────────────────────────────────────────

def _interactive_loop(agent: ResearchAgent) -> None:

    while True:
        try:
            user_input = console.input("[bold blue]You:[/bold blue] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit", "q"):
            console.print("Goodbye!")
            break
        if user_input.lower() == "sources":
            console.print(f"[cyan]{agent.source_count}[/cyan] document(s) loaded.")
            continue
        if user_input.lower().startswith("add "):
            src = user_input[4:].strip()
            agent.add_sources([src])
            console.print(f"[green]Added:[/green] {src}")
            continue

        answer = agent.ask(user_input)

        _print_answer(answer)


# ── CLI entry-point ──────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Research Agent – answers questions with citations",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--sources", nargs="*", default=[],
        help="File paths or URLs to use as source documents",
    )
    parser.add_argument(
        "--question", "-q", default="",
        help="Single question to answer (non-interactive mode)",
    )
    parser.add_argument(
        "--batch", "-b", default="",
        help="Path to a text file with one question per line",
    )
    parser.add_argument(
        "--no-search", action="store_true",
        help="Disable web search (use only --sources)",
    )
    parser.add_argument(
        "--top-k", type=int, default=None,
        help="Number of chunks to retrieve (default from .env / config)",
    )
    args = parser.parse_args()

    # Validate config
    try:
        config.validate()
    except EnvironmentError as e:
        console.print(f"[bold red]Configuration error:[/bold red] {e}")
        sys.exit(1)

    agent = ResearchAgent(
        sources=args.sources or None,
        search_enabled=not args.no_search,
    )

    # ── Single question ──────────────────────────────────────────────────────
    if args.question:
        answer = agent.ask(args.question, top_k=args.top_k)
        _print_answer(answer)
        return

    # ── Batch mode ───────────────────────────────────────────────────────────
    if args.batch:
        questions = Path(args.batch).read_text(encoding="utf-8").splitlines()
        questions = [q.strip() for q in questions if q.strip()]
        for num, q in enumerate(questions, start=1):
            console.print(f"\n[bold]Q{num}:[/bold] {q}")
            answer = agent.ask(q, top_k=args.top_k)
            _print_answer(answer, question_num=num)
        return

    # ── Interactive mode ─────────────────────────────────────────────────────
    _interactive_loop(agent)


if __name__ == "__main__":
    main()
