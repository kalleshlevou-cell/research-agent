#!/usr/bin/env python
"""
demo.py – Run the Research Agent against the sample corpus.

Usage:
    python demo.py                     # answers all sample questions
    python demo.py --web               # also enables live web search
    python demo.py -q "Your question"  # answer a single question
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table

# Add project root to path so imports work when run as a script
sys.path.insert(0, str(Path(__file__).parent))

from agent import config
from agent.research_agent import ResearchAgent

console = Console()

SAMPLE_SOURCES = [
    "sample_data/climate_report.txt",
    "sample_data/ai_progress.txt",
    "sample_data/space_exploration.txt",
    "sample_data/renewable_energy.txt",
    "sample_data/quantum_computing.txt",
    "sample_data/marine_biology.txt",
    "sample_data/electric_vehicles.txt",
    "sample_data/genomics.txt",
]

SAMPLE_QUESTIONS = [
    "How much has global temperature risen above pre-industrial levels?",
    "What did GPT-4 score on the Bar Examination?",
    "What achievements has the Ingenuity helicopter made on Mars?",
    "How is AI being used in healthcare?",
    "What is the population of Tokyo as of 2024?",  # out-of-scope test
]


def print_answer(answer, idx: int) -> None:
    console.print(Rule(f"[bold cyan]Q{idx}[/bold cyan]"))
    console.print(f"[bold]Question:[/bold] {answer.question}\n")

    if not answer.sufficient:
        console.print(Panel(
            answer.answer,
            title="⚠  Insufficient Context",
            border_style="yellow",
        ))
    else:
        console.print(Markdown(answer.answer))

    if answer.sources_used:
        table = Table(show_lines=True, style="dim")
        table.add_column("ID", style="bold cyan")
        table.add_column("Title")
        table.add_column("Origin")
        for src in answer.sources_used:
            table.add_row(src["source_id"], src["title"], src["origin"])
        console.print(table)
    console.print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Research Agent demo")
    parser.add_argument("--web", action="store_true", help="Enable live web search")
    parser.add_argument("-q", "--question", default="", help="Single question")
    args = parser.parse_args()

    try:
        config.validate()
    except EnvironmentError as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        sys.exit(1)

    console.print(Panel(
        "[bold green]Research Agent – Demo[/bold green]\n"
        f"Sources: {', '.join(SAMPLE_SOURCES)}\n"
        f"Web search: {'[green]enabled[/green]' if args.web else '[dim]disabled[/dim]'}",
        title="Research Agent",
        border_style="green",
    ))

    agent = ResearchAgent(sources=SAMPLE_SOURCES, search_enabled=args.web)
    console.print(f"[green]✓[/green] Loaded {agent.source_count} source document(s)\n")

    questions = [args.question] if args.question else SAMPLE_QUESTIONS

    for idx, q in enumerate(questions, start=1):
        with console.status(f"[bold green]Researching Q{idx}…[/bold green]"):
            answer = agent.ask(q)
        print_answer(answer, idx)


if __name__ == "__main__":
    main()
