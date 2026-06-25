# RAG Q&A Demo (LangChain + OpenRouter)

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![LangChain](https://img.shields.io/badge/built%20with-LangChain-1c3c3c)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A small command-line retrieval-augmented Q&A demo. Point it at a folder of your own
documents, build an index, and ask questions — answers are grounded in your docs and
cite the source chunks they came from.

## Demo

```text
$ python rag.py ingest
Loaded 1 document(s) -> 2 chunk(s). Embedding...
Index saved to 'index/'. Ready to ask.

$ python rag.py ask "When do nightly syncs run, and what happens if one fails?"

Nightly syncs run at 02:00 UTC, with each region (US, EU, APAC) syncing
sequentially. If a region fails, it is retried up to three times before an
alert is raised.

Sources:
  [1] docs\sample.md
      ## Sync schedule Nightly syncs run at 02:00 UTC. Each region (US, EU, APAC)...
  [2] docs\sample.md
      ## On-call and alerts Alerts are sent to the #nimbus-oncall Slack channel...
```

> Example output using the bundled `docs/sample.md`. Asking something the docs don't
> cover makes the model say it doesn't know — grounding, not hallucination.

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

## License

[MIT](LICENSE)
