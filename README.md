# RAG Q&A Demo (LangChain + OpenRouter)

A small command-line retrieval-augmented Q&A demo. Point it at a folder of your own
documents, build an index, and ask questions — answers are grounded in your docs and
cite the source chunks they came from.

## How it works
- **Embeddings run locally and free** via `sentence-transformers` (`all-MiniLM-L6-v2`).
  No API key needed for this step; it runs offline after the first ~80 MB model download.
- **Answer generation runs through OpenRouter** (OpenAI-compatible chat endpoint) using LangChain.
- **FAISS** stores the embedded chunks on disk — no database to run.

> OpenRouter only serves chat/completions (no embeddings endpoint), which is exactly why
> embeddings are handled locally.

## Quickstart

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows:        .venv\Scripts\activate
# macOS / Linux:  source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add your OpenRouter key
cp .env.example .env        # then edit .env and paste your key
# Get a key at https://openrouter.ai/keys

# 4. Add documents (.txt, .md, or .pdf) to the docs/ folder
#    A sample doc is included so it works out of the box.

# 5. Build the index
python rag.py ingest

# 6. Ask questions
python rag.py ask "When do nightly syncs run?"
python rag.py ask            # interactive loop
```

## Configuration
Set in `.env`:
- `OPENROUTER_API_KEY` (required) — your OpenRouter key.
- `OPENROUTER_MODEL` (optional) — any OpenRouter model id. Defaults to
  `anthropic/claude-3.5-sonnet`. Swap in a free model for cost-free demoing.

## Notes
- `sentence-transformers` pulls in `torch`, the one heavy dependency — the standard cost
  of free local embeddings.
- The `ingest` step needs no network (after the first model download); only `ask` calls OpenRouter.
- Re-run `python rag.py ingest` whenever you change the contents of `docs/`.
