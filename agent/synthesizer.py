"""
synthesizer.py – Build the final cited answer from retrieved chunks.

Strategy:
1. Format each retrieved chunk as a numbered context block with its source ID.
2. Ask the LLM to answer the question using ONLY the provided context and to
   cite sources by their [src-N] tags.
3. Post-process the output to verify citations are present.
"""
from __future__ import annotations

import re
import textwrap
from dataclasses import dataclass, field
from typing import List, Tuple

from .chunker import Chunk
from .llm import chat


SYSTEM_PROMPT = """You are a rigorous research assistant. Your job is to answer
questions accurately using ONLY the context passages provided below.

Rules:
1. Cite every factual claim using the inline tag format [SOURCE_ID], e.g. [src-1].
2. If the same fact appears in multiple sources, cite all of them.
3. If the provided context does NOT contain enough information to answer the
   question, respond with:
   "INSUFFICIENT CONTEXT: The provided sources do not contain enough information
   to answer this question. Specifically, [explain what is missing]."
4. Do NOT fabricate information or use external knowledge.
5. Write in clear, concise prose. Use bullet points where appropriate.
6. End your response with a "## References" section that lists every cited source
   with its title and origin (these will be filled in from metadata – just list
   the [SOURCE_ID] tags you used).
"""


@dataclass
class CitedAnswer:
    """The final output returned to the user."""

    question: str
    answer: str
    citations: List[str]            # unique source IDs cited in the answer
    sources_used: List[dict]        # [{source_id, title, origin}]
    sufficient: bool = True         # False if LLM flagged insufficient context
    retrieved_chunks: List[Chunk] = field(default_factory=list)


def build_context_block(chunks: List[Tuple[Chunk, float]]) -> str:
    """Format retrieved chunks into a numbered context string for the prompt."""
    lines = []
    seen_sources: dict[str, str] = {}  # source_id -> title

    for rank, (chunk, score) in enumerate(chunks, start=1):
        seen_sources[chunk.source_id] = chunk.title
        block = (
            f"--- CONTEXT PASSAGE {rank} ---\n"
            f"SOURCE_ID: {chunk.source_id}\n"
            f"TITLE: {chunk.title}\n"
            f"ORIGIN: {chunk.origin}\n"
            f"RELEVANCE_SCORE: {score:.3f}\n\n"
            f"{chunk.text}\n"
        )
        lines.append(block)

    return "\n".join(lines)


def synthesize(
    question: str,
    retrieved: List[Tuple[Chunk, float]],
) -> CitedAnswer:
    """
    Given a question and a ranked list of (Chunk, score) pairs,
    call the LLM and return a CitedAnswer.
    """
    if not retrieved:
        return CitedAnswer(
            question=question,
            answer=(
                "INSUFFICIENT CONTEXT: No source documents or search results "
                "were provided or found for this question."
            ),
            citations=[],
            sources_used=[],
            sufficient=False,
        )

    context_str = build_context_block(retrieved)

    user_message = (
        f"## Context Passages\n\n{context_str}\n\n"
        f"## Question\n\n{question}\n\n"
        "Please answer the question using only the context above. "
        "Remember to cite sources with [SOURCE_ID] tags."
    )

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]

    raw_answer = chat(messages)

    # ── Extract cited source IDs ─────────────────────────────────────────────
    cited_ids = sorted(set(re.findall(r"\[(src-\d+|web-\d+|inline)\]", raw_answer)))

    # ── Build sources_used metadata ─────────────────────────────────────────
    chunk_map: dict[str, Chunk] = {c.source_id: c for c, _ in retrieved}
    sources_used = []
    seen = set()
    for sid in cited_ids:
        if sid in chunk_map and sid not in seen:
            c = chunk_map[sid]
            sources_used.append({
                "source_id": sid,
                "title": c.title,
                "origin": c.origin,
            })
            seen.add(sid)

    sufficient = "INSUFFICIENT CONTEXT" not in raw_answer

    return CitedAnswer(
        question=question,
        answer=raw_answer,
        citations=cited_ids,
        sources_used=sources_used,
        sufficient=sufficient,
        retrieved_chunks=[c for c, _ in retrieved],
    )
