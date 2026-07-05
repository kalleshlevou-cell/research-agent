"""
llm.py – Unified LLM call that supports OpenAI and Anthropic.

The model is selected via the LLM_MODEL env var (config.LLM_MODEL).
Claude models are routed to Anthropic; everything else goes to OpenAI.
"""
from __future__ import annotations

from typing import List, Dict

from . import config


Message = Dict[str, str]  # {"role": "user"|"assistant"|"system", "content": str}


def chat(messages: List[Message], *, temperature: float = 0.2) -> str:
    """
    Send a list of messages to the configured LLM and return the reply text.

    Raises RuntimeError if no valid provider is configured.
    """
    model = config.LLM_MODEL

    if model.startswith("claude"):
        return _anthropic_chat(messages, model=model, temperature=temperature)
    else:
        return _openai_chat(messages, model=model, temperature=temperature)


# ── OpenAI ───────────────────────────────────────────────────────────────────

def _openai_chat(messages: List[Message], model: str, temperature: float) -> str:
    if not config.OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY not set.")

    import openai
    client = openai.OpenAI(api_key=config.OPENAI_API_KEY)
    response = client.chat.completions.create(
        model=model,
        messages=messages,  # type: ignore[arg-type]
        temperature=temperature,
    )
    return response.choices[0].message.content or ""


# ── Anthropic ────────────────────────────────────────────────────────────────

def _anthropic_chat(messages: List[Message], model: str, temperature: float) -> str:
    if not config.ANTHROPIC_API_KEY:
        raise RuntimeError("ANTHROPIC_API_KEY not set.")

    import anthropic
    client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)

    # Anthropic requires system messages to be passed separately
    system = ""
    filtered: List[Message] = []
    for m in messages:
        if m["role"] == "system":
            system = m["content"]
        else:
            filtered.append(m)

    kwargs: Dict = dict(
        model=model,
        max_tokens=4096,
        temperature=temperature,
        messages=filtered,
    )
    if system:
        kwargs["system"] = system

    response = client.messages.create(**kwargs)
    return response.content[0].text  # type: ignore[index]
