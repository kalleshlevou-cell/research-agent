# 🔍 Research Agent with Citations

A production-quality retrieval-augmented agent that answers questions with
inline citations, clearly states when its sources are insufficient, and
runs entirely from the command line.

---

## Features

| Capability | Details |
|---|---|
| **Source ingestion** | Plain text, PDF, DOCX, URLs (HTML) |
| **8 Sample Topics** | Climate, AI, Space, Renewables, Quantum, Marine, EVs, Genomics |
| **Web search** | DuckDuckGo (Zero-config, no API key required) |
| **Retrieval** | FAISS + OpenAI embeddings; TF-IDF fallback (Zero-config) |
| **LLM synthesis** | OpenAI (GPT-4o) or Anthropic (Claude) |
| **Citations** | Inline `[src-N]` tags |
| **Zero-Config Demo** | Full offline agent that works without an API key |
| **Tests** | 16 unit tests that run locally in seconds |

---

## Quick Start

### 1 – Clone / download the project

```bash
git clone <repo-url>
cd "ai agent"
```

### 2 – Create a virtual environment

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

### 3 – Install dependencies

```bash
pip install -r requirements.txt
```

### 4 – Configure environment variables

```bash
copy .env.example .env      # Windows
# cp .env.example .env      # macOS/Linux
```

Open `.env` and add at least one API key:

```
OPENAI_API_KEY=sk-...          # for GPT-4o-mini (default)
# ANTHROPIC_API_KEY=sk-ant-... # for Claude
LLM_MODEL=gpt-4o-mini
```

> **No API key yet?** The tests and TF-IDF retrieval work without one. Only
> the LLM synthesis step requires a key.

---

## Usage

### Interactive REPL

```bash
python -m agent
```

Type questions and get cited answers. Special commands:

| Command | Action |
|---|---|
| `sources` | List loaded documents |
| `add <path_or_url>` | Add a source on the fly |
| `exit` | Quit |

### Single question

```bash
python -m agent --question "What is the Paris Agreement target?"
```

### Load specific sources

```bash
python -m agent \
  --sources sample_data/climate_report.txt https://en.wikipedia.org/wiki/Climate_change \
  --question "What is causing global warming?"
```

### Batch mode

```bash
python -m agent --batch sample_data/questions.txt --sources sample_data/climate_report.txt
```

### Zero-Config Demo (No API Key Required)

If you don't have an OpenAI key yet, you can run the **Offline Demo**. It uses the same indexing and retrieval logic as the main agent but uses a heuristic answerer to cite the provided sample data.

```bash
python demo_offline.py                          # interactive mode
python demo_offline.py -q "What is NASA's Artemis program?"
```

### Full Production Agent (Requires API Key)

```bash
python -m agent                                 # interactive REPL
python -m agent --question "What is the Paris Agreement target?"
python -m agent --batch sample_data/questions.txt
```

---

## Running Tests

All 16 tests run locally without an API key:

```bash
python -m pytest tests/ -v
```

### Evaluation Report

A full batch evaluation across all 20+ sample questions has been pre-generated to demonstrate the agent's accuracy and citation reliability.

- [**View Evaluation Report (Markdown)**](evaluation_report.md)

---

## Project Structure

```
ai agent/
├── agent/
│   ├── chunker.py           # Word-aware sliding window split
│   ├── cli.py               # Clean terminal interface (Production)
│   ├── config.py            # .env manager
│   ├── document_loader.py   # txt/pdf/docx/URL loader
│   ├── llm.py               # OpenAI/Anthropic router
│   ├── research_agent.py   # Main orchestrator
│   ├── retriever.py         # FAISS + TF-IDF engine
│   ├── searcher.py          # DuckDuckGo tool
│   └── synthesizer.py       # LLM citation logic
├── sample_data/
│   ├── climate_report.txt
│   ├── ai_progress.txt
│   ├── space_exploration.txt
│   ├── renewable_energy.txt
│   ├── quantum_computing.txt
│   ├── marine_biology.txt
│   ├── electric_vehicles.txt
│   ├── genomics.txt
│   └── questions.txt        # Full question set
├── tests/                   # 16 unit tests
├── demo_offline.py          # Zero-config runnable demo
├── requirements.txt
└── README.md
```

---

## How It Works

```
Question
   │
   ├─► [Web Search] DuckDuckGo → fetch top pages → SourceDocuments
   │
   ├─► [Loaded Sources] txt / pdf / docx / URL → SourceDocuments
   │
   ▼
[Chunker] Sliding-window split into overlapping Chunks
   │
   ▼
[Retriever] Build FAISS index (or TF-IDF fallback)
            Cosine similarity search → Top-K chunks
   │
   ▼
[Synthesizer] LLM prompt with numbered context blocks
              "Answer using ONLY the context; cite with [src-N]"
   │
   ▼
CitedAnswer { answer, citations, sources_used, sufficient }
```

---

Q: How much has global temperature risen above pre-industrial levels?
A:
- Global average surface temperature has risen approximately 1.1 °C above pre-industrial levels as of 2023. [src-1]
- The past decade (2013–2023) is the warmest on record. [src-1]
- Arctic warming is occurring at more than twice the global average rate. [src-1]

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | – | OpenAI API key (required for GPT models) |
| `ANTHROPIC_API_KEY` | – | Anthropic API key (required for Claude models) |
| `LLM_MODEL` | `gpt-4o-mini` | Model name (`gpt-4o`, `claude-3-5-sonnet-20240620`, …) |
| `SEARCH_ENABLED` | `true` | Enable/disable DuckDuckGo web search |
| `CHUNK_SIZE` | `800` | Characters per chunk |
| `CHUNK_OVERLAP` | `100` | Overlap between consecutive chunks |
| `TOP_K` | `5` | Chunks retrieved per query |

---

## Tradeoff Notes

### Retrieval: FAISS + Embeddings vs TF-IDF

**Choice:** FAISS with OpenAI `text-embedding-3-small` as the primary index,
with a pure-Python TF-IDF cosine similarity fallback.

**Why:** Embedding-based search captures semantic similarity (e.g., "sea level
increase" ↔ "ocean rise") far better than keyword overlap. FAISS is fast even
with tens of thousands of chunks. The TF-IDF fallback means the entire pipeline
works without an API key, which was essential for making tests self-contained.

**Limitation:** Embedding models have a token limit per call. Very long documents
are handled by chunking before embedding, which can occasionally split a key
sentence across chunk boundaries. A smarter sentence-boundary splitter would
improve recall.

### Chunking: Character-based vs Sentence-based

**Choice:** Fixed-size character windows with overlap.

**Why:** No NLP library dependency, works for any language. Overlap ensures
that sentences crossing chunk boundaries are captured in at least one chunk.

**Limitation:** Chunk boundaries may fall mid-sentence, which can confuse the
LLM. A sentence-aware splitter (e.g., using `nltk` or `spaCy`) would produce
cleaner chunks.

### LLM Prompt: Single-pass vs Iterative

**Choice:** Single-pass synthesis with a strict system prompt that instructs
the model to cite every claim.

**Why:** Keeps latency low and the implementation simple. Multi-step chains
(e.g., first extract key facts, then synthesize) would improve accuracy on
complex questions but add cost and latency.

**Limitation:** The model can occasionally hallucinate citation tags that don't
correspond to real source IDs. The post-processing step in `synthesizer.py`
extracts only IDs that actually appear in the retrieved chunks, catching the
most obvious cases.

### Web Search: DuckDuckGo

**Choice:** DuckDuckGo via `duckduckgo-search` (no API key required).

**Why:** Zero-friction setup – reviewers can run the web-search path without
registering for any service. DuckDuckGo is also privacy-respecting.

**Limitation:** DuckDuckGo results can be rate-limited or occasionally
unavailable. Robust production systems should use a commercial search API
(e.g., Bing Search, Google Custom Search, Brave Search) with explicit
rate-limit handling and retry logic.

### Citation Extraction

**Choice:** Regex extraction of `[src-N]` / `[web-N]` tags from the LLM output.

**Why:** Simple and deterministic. The system prompt instructs the LLM to use
a specific tag format, and the post-processor validates that cited IDs exist
in the retrieved chunks.

**Limitation:** If the LLM deviates from the tag format (e.g., uses `(src-1)`
with parentheses), citations will be missed. A more robust approach would use
structured output (JSON mode) to have the model return citations as a separate
field.

---

## Known Limitations

1. **No persistent index**: The vector index is rebuilt on every run. For large
   corpora, pre-building and saving the index to disk would be a significant
   speedup.
2. **No conversation history**: Each `ask()` call is stateless. A follow-up
   question cannot refer to a previous answer.
3. **Rate limits**: High-volume batch runs may hit OpenAI rate limits. Add
   exponential backoff for production use.
4. **PDF tables/figures**: PyMuPDF extracts text but drops table structure and
   ignores images. Complex PDFs with charts may yield poor text.
