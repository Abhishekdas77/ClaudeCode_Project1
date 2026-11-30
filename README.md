# multi-rag-benchmark

Comparative benchmark of Standard RAG, HyDE RAG and Graph RAG for PwC India Advisory (Tax, GRC, Deal Advisory), built with LangChain + LangGraph.

> Stub — setup, usage and architecture docs will be added as phases complete.
> See [CLAUDE.md](CLAUDE.md) for the spec and [PROGRESS.md](PROGRESS.md) for status.

## Setup
```bash
cd backend && python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,llm,node2vec]"
cp ../.env.example ../.env        # then fill in the LLM settings below
python -m app.cli serve           # or: uvicorn app.main:app --reload --port 8000
cd ../frontend && npm install && npm run dev
scripts/e2e.sh                    # end-to-end check (offline LLM, no credits)
```

Never commit `.env`.

## Layout
- `backend/` — FastAPI app (`app/`) and pytest suite (`tests/`)
- `frontend/` — React + Vite + TypeScript + Tailwind UI
- `data/` — `raw/`, `processed/`, `eval/`
- `docs/` — design notes
