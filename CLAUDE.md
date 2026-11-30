# CLAUDE.md — Permanent Project Memory

## PROJECT
Comparative benchmark of **Standard RAG**, **HyDE RAG** and **Graph RAG** for PwC India Advisory (Tax, GRC, Deal Advisory), built with LangChain + LangGraph.

## FIXED STACK
- **Backend:** Python 3.11, FastAPI, LangChain, LangGraph, pydantic v2
- **Embeddings:** BAAI/bge-large-en-v1.5 (1024-dim) via sentence-transformers/HuggingFace; Node2Vec (`node2vec` lib) for graph node embeddings
- **Vector DB:** ChromaDB (HNSW). **Graph:** NetworkX, behind an interface so Neo4j can be swapped in later
- **Sparse retrieval:** rank_bm25
- **Loaders:** UnstructuredPDFLoader (PDF), Docx2txtLoader / UnstructuredWordDocumentLoader (DOCX), JSON/CSV loaders for tax tables
- **LLM:** provider-agnostic via env var `LLM_PROVIDER=anthropic|openai`; keys in `.env`, never committed. `openai` means any OpenAI-compatible endpoint: with `OPENAI_BASE_URL=https://openrouter.ai/api/v1` it serves Claude through OpenRouter (the current setup); `anthropic` is the native Anthropic API
- **Frontend:** React + Vite + TypeScript + Tailwind; react-force-graph-3d (Tab 2), React Flow (Tab 3), Recharts (Tabs 4 & 5)

## NON-NEGOTIABLE SPEC (from the problem statement)

### CO-STAR system prompt (shared by all 3 pipelines)
- **Context:** Senior Principal Advisory AI Assistant serving PwC India consultants
- **Objective:** accurate, verifiable, cited compliance analysis from indexed corpora
- **Style:** professional, analytical, structured, auditable
- **Tone:** authoritative, objective, risk-aware, precise
- **Audience:** Partners, Enterprise Clients, Tax Controllers, CROs, Audit Committees
- **Response:** structured markdown with inline statutory/clause citations and explicit gap disclosures

### Practice-area guardrails (UI switchable)
1. **Tax & Regulatory:** cite exact Section/Rule numbers; distinguish prospective amendments vs retrospective clarifications.
2. **Risk Advisory & GRC:** flag non-compliance penalties immediately; map controls to specific regulatory obligations.
3. **Deal Advisory & Corporate Finance:** highlight indemnities, MAC clauses, financial exposure thresholds.

### 6-step Graph RAG pipeline
1. Ingestion with provenance metadata
2. RecursiveCharacterTextSplitter, 600 tokens / 60 overlap + LLM entity-relation extraction; **never split legal clauses**
3. HF sub-word tokenisation matching bge-large-en-v1.5 limits + entity normalisation (CBDT = Income Tax Dept = Tax Authority)
4. 1024-dim dense embeddings + Node2Vec
5. Dual index: vector HNSW + graph adjacency (Entity → Relation → Target)
6. Hybrid engine orchestrated by LangGraph

### Hyperparameters (configurable; defaults)
`chunk_size=600`, `chunk_overlap=60`, `hyde_n=3`, `graph_hops_k=2`, `rrf_alpha=60`

### 4 KPIs
1. Retrieval Context Recall
2. Faithfulness (0.0–1.0)
3. Entity-Relation Resolution Accuracy
4. End-to-end latency (ms), split into retrieval / graph traversal / LLM inference

### 5 UI tabs
1. Ingestion + Multi-RAG chat
2. 3D spherical KG canvas with clickable node/edge filtering
3. LangGraph workflow DAG: Query Expansion → Hybrid Vector/Graph Search → RRF Fusion → Rerank → Synthesis, with toggleable nodes/edges
4. Hyperparameters & KPI telemetry
5. Comparative analysis & live benchmark

## RULES
- **Zero-hallucination:** every answer claim must carry a citation to a retrieved chunk (doc, page, section). If evidence is missing, say so explicitly.
- **NEVER hardcode benchmark numbers.** The reference latencies in the PDF (~450 / ~1200 / ~850 ms for Standard / HyDE / Graph) are *expectations to compare against*, not values to display as results. All KPIs must be measured.
- Type hints, docstrings, and pytest tests for each module; small commits with clear messages.
- Keep `PROGRESS.md` updated after every phase (done / next / known issues).
- Never commit `.env` or API keys; update `.env.example` when adding config.
