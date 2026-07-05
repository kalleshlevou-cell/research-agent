"""
config.py – Central configuration loaded from .env
"""
import os
from dotenv import load_dotenv

load_dotenv()

# ── LLM ────────────────────────────────────────────────────────────────────
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
LLM_MODEL: str = os.getenv("LLM_MODEL", "gpt-4o-mini")

# ── Search ──────────────────────────────────────────────────────────────────
SEARCH_ENABLED: bool = os.getenv("SEARCH_ENABLED", "true").lower() == "true"

# ── Retrieval ───────────────────────────────────────────────────────────────
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "100"))
TOP_K: int = int(os.getenv("TOP_K", "5"))


def validate() -> None:
    """Raise early if the environment is mis-configured."""
    if not OPENAI_API_KEY and not ANTHROPIC_API_KEY:
        raise EnvironmentError(
            "No LLM API key found. Set OPENAI_API_KEY or ANTHROPIC_API_KEY in .env"
        )
