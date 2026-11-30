"""Shared fixtures."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))


_LLM_ENV = ["LLM_PROVIDER", "ANTHROPIC_API_KEY", "ANTHROPIC_MODEL", "OPENAI_API_KEY", "OPENAI_MODEL", "OPENAI_BASE_URL"]


@pytest.fixture(autouse=True)
def _isolate_from_real_llm_config(monkeypatch):
    """Tests must never read a developer's `.env` / environment: a real key there would make the CLI/API pick the
    LLM extractor and call a live (paid) service. Individual tests still build `Settings(...)` explicitly."""
    from app import config

    monkeypatch.setitem(config.Settings.model_config, "env_file", None)
    for k in _LLM_ENV:
        monkeypatch.delenv(k, raising=False)
    config.get_settings.cache_clear()
    yield
    config.get_settings.cache_clear()


@pytest.fixture(scope="session")
def raw_dir() -> Path:
    """Directory holding the SYNTHETIC SAMPLE corpus."""
    return ROOT / "data" / "raw"


@pytest.fixture(scope="session")
def bge_tok():
    """Real bge-large-en-v1.5 tokenizer (skips if it cannot be loaded offline/online)."""
    from app.pipeline.tokenization import BgeTokenizer

    tok = BgeTokenizer()
    try:
        tok.count("probe")
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"bge tokenizer unavailable: {exc}")
    return tok


class WordTokenizer:
    """Fake HF tokenizer: one token per whitespace-separated word (fast, deterministic)."""

    def __call__(self, text, add_special_tokens=False, verbose=False, return_offsets_mapping=False):
        import re

        spans = [m.span() for m in re.finditer(r"\S+", text)]
        out = {"input_ids": list(range(len(spans)))}
        if return_offsets_mapping:
            out["offset_mapping"] = spans
        return out

    def tokenize(self, text):
        return text.split()


@pytest.fixture
def word_tok():
    """BgeTokenizer backed by the fake whitespace tokenizer."""
    from app.pipeline.tokenization import BgeTokenizer

    return BgeTokenizer(tokenizer=WordTokenizer())


class BowEncoder:
    """Fake sentence-transformers model: hashed bag-of-words -> L2-normalised 1024-d vectors.

    Lexically similar texts get similar vectors, so retrieval tests are meaningful without
    downloading/running the real model. Records every ``encode`` call.
    """

    def __init__(self, dim: int = 1024, normalise: bool = True) -> None:
        self.dim, self.normalise, self.calls = dim, normalise, []

    def encode(self, texts, batch_size=32, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False):
        import hashlib
        import re

        import numpy as np

        self.calls.append({"texts": list(texts), "batch_size": batch_size})
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
            if self.normalise and out[i].any():
                out[i] /= np.linalg.norm(out[i])
        return out


@pytest.fixture
def bow_encoder() -> BowEncoder:
    return BowEncoder()


@pytest.fixture
def make_embedder(bge_tok, tmp_path):
    """Factory for a BgeEmbedder backed by the fake encoder (real tokenizer)."""
    from app.pipeline.embeddings import BgeEmbedder

    def factory(encoder=None, cache: bool = False, tokenizer=None, **kw):
        return BgeEmbedder(model=encoder or BowEncoder(), tokenizer=tokenizer or bge_tok,
                           cache_dir=(tmp_path / "ecache") if cache else None, **kw)

    return factory


# ----------------------------------------------------------------- engine fixtures
class ScriptedLLM:
    """Fake chat model: ``handler(messages) -> str``; records calls."""

    def __init__(self, handler=None):
        self.calls = []
        self.handler = handler or self.default_handler

    @staticmethod
    def default_handler(messages):
        import re

        system, human = messages[0].content, messages[-1].content
        if "HYPOTHETICAL" in system:
            angle = re.search(r"Angle: ([^-\n]+)", human).group(1).strip()
            return f"Hypothetical passage about {angle}: Circular Beta amends Section Gamma."
        tags = re.findall(r"(?m)^(\[[^\]\n]+ · [^\]\n]+\])$", human)
        cites = " ".join(tags[:2])
        return f"The answer follows from the sources. {cites}\n\nEvidence gaps\n- nothing further"

    def invoke(self, messages):
        from langchain_core.messages import AIMessage

        self.calls.append(messages)
        return AIMessage(content=self.handler(messages))

    @property
    def synth_calls(self):
        return [c for c in self.calls if "HYPOTHETICAL" not in c[0].content and "rank passages" not in c[0].content]

    @property
    def hyde_calls(self):
        return [c for c in self.calls if "HYPOTHETICAL" in c[0].content]


MINI_CHUNKS = {
    "docA#p1-0-aaaaaaa1": ("docA", 1, "Para 1", "tax", "Alpha Authority issues Circular Beta for deductors.", ["X", "CIRC"]),
    "docA#p2-0-aaaaaaa2": ("docA", 2, "Para 2", "tax", "Circular Beta amends Section Gamma on digital services.", ["CIRC", "SEC"]),
    "docB#p1-0-aaaaaaa3": ("docB", 1, "Clause 4", "deal", "Section Gamma sets the withholding rate.", ["SEC"]),
    "docC#p1-0-aaaaaaa4": ("docC", 1, "Clause 9", "deal", "Clause Delta of the agreement indemnifies tax under Section Gamma.", ["DELTA", "SEC"]),
    "docD#p1-0-aaaaaaa5": ("docD", 1, "Control 1", "grc", "Unrelated KYC record retention control.", []),
}
C1, C2, C3, C4, C5 = list(MINI_CHUNKS)


@pytest.fixture
def mini_deps(tmp_path, bge_tok):
    """Tiny real stores (Chroma, SQLite, BM25, NetworkX) + fake encoder + scripted LLM.

    Graph: Alpha Authority(X) -ISSUES-> Circular Beta(CIRC) -AMENDS-> Section Gamma(SEC) <-REFERS_TO- Clause Delta.
    A 1-hop search from X reaches C1,C2; 2 hops add C3; 3 hops add C4.
    """
    from langchain_core.documents import Document

    from app.engines.runtime import EngineDeps
    from app.pipeline.embeddings import BgeEmbedder
    from app.pipeline.graph_store import NetworkXGraphStore
    from app.pipeline.vector_store import BM25Index, ChunkStore, VectorStore

    embedder = BgeEmbedder(model=BowEncoder(), tokenizer=bge_tok)
    chunks = [Document(page_content=t, metadata={"chunk_id": cid, "doc_id": d, "page": p, "section": s,
                                                 "sections": [s], "practice_area": area})
              for cid, (d, p, s, area, t, _) in MINI_CHUNKS.items()]
    vs, cs = VectorStore(tmp_path / "chroma"), ChunkStore(tmp_path / "c.sqlite")
    vs.add_chunks(chunks, embedder.embed_documents([c.page_content for c in chunks]))
    cs.upsert(chunks, {cid: v[5] for cid, v in MINI_CHUNKS.items()})
    g = NetworkXGraphStore()
    g.add_entity("X", "Alpha Authority", "Authority", ["AA"], [C1])
    g.add_entity("CIRC", "Circular Beta", "Circular", [], [C2])
    g.add_entity("SEC", "Section Gamma", "Statute/Section", [], [C3])
    g.add_entity("DELTA", "Clause Delta", "Clause", [], [C4])
    g.add_relation("X", "ISSUES", "CIRC", [C1])
    g.add_relation("CIRC", "AMENDS", "SEC", [C2])
    g.add_relation("DELTA", "REFERS_TO", "SEC", [C4])
    llm = ScriptedLLM()
    events = []
    deps = EngineDeps(embedder=embedder, vectors=vs, bm25=BM25Index.from_chunks(chunks), chunks=cs, graph=g,
                      llm=llm, reranker=None, event_sink=events.append)
    deps.sink_events = events  # type: ignore[attr-defined]
    yield deps
    cs.close()


# ------------------------------------------------------------- evaluation fixtures
@pytest.fixture
def mini_gold():
    """Gold set matching the mini corpus (docA..docC) and its graph."""
    from app.evaluation.gold import GoldSet

    def fact(doc, section, quote):
        return {"fact": quote, "doc": doc, "section": section, "evidence_quote": quote}

    return GoldSet.model_validate({
        "entities": {
            "alpha": {"name": "Alpha Authority", "type": "Authority", "aliases": ["AA", "the Alpha body"]},
            "beta": {"name": "Circular Beta", "type": "Circular", "aliases": []},
            "gamma": {"name": "Section Gamma", "type": "Section", "aliases": []},
            "delta": {"name": "Clause Delta", "type": "Clause", "aliases": []},
            "ghost": {"name": "Ghost Agency", "type": "Authority", "aliases": []},
        },
        "questions": [
            {"qid": "Q1", "practice_area": "tax", "type": "simple_keyword", "question": "What does Alpha Authority issue?",
             "ground_truth_answer": "Circular Beta", "facts": [fact("docA", "Para 1", "Alpha Authority issues Circular Beta")],
             "gold_triples": [{"source": "alpha", "predicate": "ISSUES", "target": "beta"}]},
            {"qid": "Q2", "practice_area": "tax", "type": "multi_hop", "question": "Which section does the circular from AA amend and who is indemnified under it?",
             "ground_truth_answer": "Section Gamma", "facts": [fact("docA", "Para 2", "Circular Beta amends Section Gamma"),
                                                                 fact("docC", "Clause 9", "Clause Delta of the agreement indemnifies tax")],
             "gold_triples": [{"source": "beta", "predicate": "AMENDS", "target": "gamma"},
                              {"source": "delta", "predicate": "REFERS_TO", "target": "gamma"},
                              {"source": "ghost", "predicate": "ISSUES", "target": "beta"}]},
            {"qid": "Q3", "practice_area": "deal", "type": "vocab_mismatch", "question": "What is the withholding rate?",
             "ground_truth_answer": "see Section Gamma", "facts": [fact("docB", "Clause 4", "Section Gamma sets the withholding rate")],
             "gold_triples": []},
        ],
    })
