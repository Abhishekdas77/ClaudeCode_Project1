"""Retrieval nodes shared by the engines (each wrapped by ``runtime.make_node``)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable

from langchain_core.messages import HumanMessage, SystemMessage

from app.engines.fusion import rrf
from app.engines.runtime import Ctx, EngineDeps, build_graph_filter, edge_on, is_enabled
from app.engines.state import Hit, RAGState

CANDIDATE_MIN = 10  # per-list candidates for the hybrid engine
FUSED_LIMIT = 20  # chunks that go into the reranker

HYDE_ANGLES: tuple[tuple[str, str], ...] = (
    ("statutory text", "the operative statutory / regulatory text (sections, rules, definitions, rates, thresholds)"),
    ("procedural/compliance", "procedures, filings, deadlines and compliance steps a company must follow"),
    ("penalty/exposure", "penalties, interest, liabilities, indemnities and financial exposure for non-compliance"),
    ("scope/definitions", "scope of application, definitions and who is covered"),
    ("amendments/applicability", "amendments, effective dates and whether changes are prospective or retrospective"),
)
HYDE_SYSTEM = (
    "You write short HYPOTHETICAL reference passages that are used ONLY to search a document index. "
    "Write 3-4 sentences in the register of an Indian regulatory circular, statute, policy or contract, "
    "covering the requested angle for the question. Use concrete vocabulary (section numbers, authority names, "
    "amounts) a real document would use. The passage is never shown to the user and is not evidence."
)


def _text(resp: Any) -> str:
    c = getattr(resp, "content", resp)
    if isinstance(c, str):
        return c
    return " ".join(b.get("text", "") for b in c if isinstance(b, dict)) if isinstance(c, list) else str(c)


def _merge_best(per_query: Iterable[tuple[str, str, list[Any]]], source: str, k: int) -> list[Hit]:
    """Merge several searches into one list: keep each chunk's best score, then sort and dedupe."""
    best: dict[str, tuple[float, str, str]] = {}
    for src, via, results in per_query:
        for chunk_id, score in results:
            if chunk_id not in best or score > best[chunk_id][0]:
                best[chunk_id] = (score, via, src)
    ordered = sorted(best.items(), key=lambda kv: (-kv[1][0], kv[0]))[:k]
    return [Hit(chunk_id=c, score=s, source=src if src == "hyde" else source, rank=i + 1, via_query=via)  # type: ignore[arg-type]
            for i, (c, (s, via, src)) in enumerate(ordered)]


# ------------------------------------------------------------------ expand
def make_expand(deps: EngineDeps):
    """Graph-RAG query expansion: entity linking + synonym/alias query variants."""

    def expand(state: RAGState, ctx: Ctx) -> dict[str, Any]:
        query = state["query"]
        flt = build_graph_filter(state)
        with ctx.span("graph_traversal_ms"):
            linked = [n for n in deps.graph.find_nodes(query)
                      if (node := deps.graph.get_node(n)) is not None and (flt is None or flt.allows_node(node))]
            nodes = [deps.graph.get_node(n) for n in linked[:3]]
        names = [n.name for n in nodes if n and n.name.lower() not in query.lower()]
        aliases = [a for n in nodes if n for a in n.aliases[:2] if a.lower() not in query.lower()]
        variants = [query]
        if names or aliases:
            variants.append(" ".join([query, *names, *aliases[:3]]))
            variants.append(" ".join(names or aliases))
        return {"linked_entities": linked, "expanded_queries": list(dict.fromkeys(v for v in variants if v.strip()))}

    return expand


def expand_passthrough(state: RAGState) -> dict[str, Any]:
    return {"expanded_queries": [state["query"]], "linked_entities": []}


# --------------------------------------------------------------- HyDE expand
def make_hyde_expand(deps: EngineDeps):
    """Multi-HyDE: one hypothetical passage per regulatory angle (N = hyperparams.hyde_n)."""

    def hyde_expand(state: RAGState, ctx: Ctx) -> dict[str, Any]:
        n = state["hyperparams"].hyde_n
        passages: list[str] = []
        errors: list[str] = []
        for i in range(n):
            angle, desc = HYDE_ANGLES[i % len(HYDE_ANGLES)]
            try:
                with ctx.span("llm_ms"):
                    resp = deps.llm.invoke([SystemMessage(content=HYDE_SYSTEM), HumanMessage(
                        content=f"Question: {state['query']}\nAngle: {angle} - {desc}\nHypothetical passage:")])
            except Exception as exc:  # one failed passage must not sink the query: fall back to what we have
                errors.append(f"hyde_expand: passage {i + 1}/{n} failed ({type(exc).__name__}: {str(exc)[:160]})")
                if len(errors) >= 2:  # provider is down: stop burning timeouts
                    break
                continue
            text = _text(resp).strip()
            if text:
                passages.append(text)
        if errors:
            return {"hyde_passages": passages, "expanded_queries": [state["query"]], "errors": errors}
        return {"hyde_passages": passages, "expanded_queries": [state["query"]]}

    return hyde_expand


def hyde_passthrough(state: RAGState) -> dict[str, Any]:
    return {"hyde_passages": [], "expanded_queries": [state["query"]]}


# ------------------------------------------------------------------- vector
def make_vector(deps: EngineDeps, *, candidates: bool):
    """Dense search over the expanded queries and HyDE passages; results merged by best score.

    ``candidates=False`` -> ``top_k`` results (standard / HyDE final list); ``True`` -> a larger
    candidate list for RRF (graph engine).
    """

    def vector(state: RAGState, ctx: Ctx) -> dict[str, Any]:
        k = max(state["top_k"] * 2, CANDIDATE_MIN) if candidates else state["top_k"]
        # an edge toggled off means the upstream output does not reach this node
        queries = (state.get("expanded_queries") or [state["query"]]) if edge_on(state, "expand->vector") else [state["query"]]
        passages = (state.get("hyde_passages") or []) if edge_on(state, "hyde_expand->vector") else []
        searches: list[tuple[str, str, list[tuple[str, float]]]] = []
        area, docs = state.get("area_filter"), state.get("doc_filter")
        with ctx.span("retrieval_ms"):
            for q in queries:
                res = deps.vectors.query(deps.embedder.embed_query(q), k, area, docs)
                searches.append(("vector", q, [(h.chunk_id, h.score) for h in res]))
            for i, p in enumerate(passages):  # hypothetical documents are embedded like documents
                vec = deps.embedder.embed_documents([p])[0]
                res = deps.vectors.query(vec, k, area, docs)
                searches.append(("hyde", f"hyde[{i + 1}]", [(h.chunk_id, h.score) for h in res]))
        return {"vector_hits": _merge_best(searches, "vector", k)}

    return vector


# --------------------------------------------------------------------- bm25
def make_bm25(deps: EngineDeps):
    def bm25(state: RAGState, ctx: Ctx) -> dict[str, Any]:
        k = max(state["top_k"] * 2, CANDIDATE_MIN)
        with ctx.span("retrieval_ms"):
            queries = (state.get("expanded_queries") or [state["query"]]) if edge_on(state, "expand->bm25") else [state["query"]]
            searches = [("bm25", q, deps.bm25.search(q, k, state.get("area_filter"), state.get("doc_filter")))
                        for q in queries]
        return {"bm25_hits": _merge_best(searches, "bm25", k)}

    return bm25


# -------------------------------------------------------------------- graph
def make_graph(deps: EngineDeps):
    """k-hop traversal from the linked entities; graph hits are resolved back to chunks.

    A chunk's score is the sum over reached nodes/edges that cite it of ``1 / (1 + hop)``, so
    evidence close to the query entities ranks first.
    """

    def graph(state: RAGState, ctx: Ctx) -> dict[str, Any]:
        k = max(state["top_k"] * 2, CANDIDATE_MIN)
        flt = build_graph_filter(state)
        g = deps.graph
        with ctx.span("graph_traversal_ms"):
            if not edge_on(state, "expand->graph"):
                seeds: list[str] = []  # edge cut: no linked entities reach the graph search
            else:
                seeds = state.get("linked_entities") or [
                    n for n in g.find_nodes(state["query"])
                    if (node := g.get_node(n)) is not None and (flt is None or flt.allows_node(node))]
            if not seeds:
                return {"graph_hits": [], "linked_entities": []}
            hood = g.neighbors(seeds, k_hops=state["graph_hops"], flt=flt)
            score: dict[str, float] = defaultdict(float)
            best: dict[str, tuple[float, str]] = {}
            for node in hood.nodes:
                w = 1.0 / (1 + hood.hops[node.id])
                for c in node.chunk_ids:
                    score[c] += w
                    if c not in best or w > best[c][0]:
                        best[c] = (w, node.id)
            for e in hood.edges:
                w = 1.0 / (1 + min(hood.hops.get(e.source, 9), hood.hops.get(e.target, 9)))
                for c in e.evidence_chunk_ids:
                    score[c] += w
                    if c not in best or w > best[c][0]:
                        best[c] = (w, e.target if hood.hops.get(e.target, 9) >= hood.hops.get(e.source, 9) else e.source)
            area, docs = state.get("area_filter"), state.get("doc_filter")
            hits: list[Hit] = []
            for c in sorted(score, key=lambda c: (-score[c], c)):
                doc = deps.chunks.get(c)
                if doc is None or (area and doc.metadata.get("practice_area") not in area) or (
                        docs and doc.metadata.get("doc_id") not in docs):
                    continue
                path = None
                if best[c][1] not in seeds:
                    for seed in seeds:  # first seed with a path within the hop budget
                        sp = g.shortest_paths(seed, best[c][1], max_length=state["graph_hops"], limit=1, flt=flt)
                        if sp:
                            path = sp[0].nodes
                            break
                hits.append(Hit(chunk_id=c, score=round(score[c], 6), source="graph", rank=len(hits) + 1, graph_path=path))
                if len(hits) >= k:
                    break
        return {"graph_hits": hits, "linked_entities": list(seeds)}

    return graph


def graph_passthrough(state: RAGState) -> dict[str, Any]:
    return {"graph_hits": []}


# --------------------------------------------------------------------- fuse
def _fusion_inputs(state: RAGState) -> dict[str, list[Hit]]:
    """Retrieval lists that reach fusion (an ``X->fuse`` edge toggled off drops list X)."""
    lists = {"bm25": state.get("bm25_hits", []), "vector": state.get("vector_hits", []),
             "graph": state.get("graph_hits", [])}
    return {name: hits for name, hits in lists.items() if edge_on(state, f"{name}->fuse")}


def make_fuse(deps: EngineDeps):
    def fuse(state: RAGState, ctx: Ctx) -> dict[str, Any]:
        with ctx.span("retrieval_ms"):
            fused = rrf(_fusion_inputs(state), alpha=state["hyperparams"].rrf_alpha, limit=FUSED_LIMIT)
        return {"fused": fused}

    return fuse


def fuse_passthrough(state: RAGState) -> dict[str, Any]:
    """Fusion off: priority concatenation (vector, graph, bm25), deduplicated, original scores kept."""
    seen: set[str] = set()
    out: list[Hit] = []
    inputs = _fusion_inputs(state)
    for h in [*inputs.get("vector", []), *inputs.get("graph", []), *inputs.get("bm25", [])]:
        if h.chunk_id not in seen:
            seen.add(h.chunk_id)
            out.append(h.model_copy(update={"rank": len(out) + 1}))
    return {"fused": out[:FUSED_LIMIT]}


# ------------------------------------------------------------------- rerank
def make_rerank(deps: EngineDeps):
    def rerank(state: RAGState, ctx: Ctx) -> dict[str, Any]:
        cands = state.get("fused") or state.get("vector_hits") or []
        n = state["rerank_top_n"]
        mode = state.get("rerank_mode", "cross_encoder")
        reranker = deps.reranker
        if mode == "none" or reranker is None or not cands:
            extra = {} if mode == "none" or not cands else {"errors": [f"rerank: no reranker configured for mode {mode!r}; kept fused order"]}
            return {"reranked": [h.model_copy(update={"rank": i + 1}) for i, h in enumerate(cands[:n])], **extra}
        docs = {c: deps.chunks.get(c) for c in (h.chunk_id for h in cands)}
        pairs = [(h.chunk_id, docs[h.chunk_id].page_content) for h in cands if docs[h.chunk_id] is not None]
        with ctx.span("llm_ms" if getattr(reranker, "uses_llm", False) else "retrieval_ms"):
            ranked = reranker.rerank(state["query"], pairs, n)
        by_id = {h.chunk_id: h for h in cands}
        return {"reranked": [by_id[c].model_copy(update={"score": float(s), "rank": i + 1})
                             for i, (c, s) in enumerate(ranked)]}

    return rerank


def rerank_passthrough(state: RAGState) -> dict[str, Any]:
    cands = state.get("fused") or state.get("vector_hits") or []
    return {"reranked": [h.model_copy(update={"rank": i + 1}) for i, h in enumerate(cands[:state["rerank_top_n"]])]}


# ----------------------------------------------------------- evidence check
def make_evidence_check(deps: EngineDeps):
    """Decide whether the reranked evidence is enough, or the graph should be expanded one more hop."""

    def check(state: RAGState, ctx: Ctx) -> dict[str, Any]:
        hits = state.get("reranked", [])
        need = state.get("min_evidence_chunks", 2)
        if len(hits) < need:
            return {"evidence_ok": False, "evidence_reason": f"only {len(hits)} chunk(s) retrieved, need {need}"}
        linked = state.get("linked_entities") or []
        if linked:
            covered: set[str] = set()
            for h in hits:
                doc = deps.chunks.get(h.chunk_id)
                if doc:
                    covered.update(doc.metadata.get("entity_ids", []))
            cov = sum(1 for e in linked if e in covered) / len(linked)
            if cov < 0.5:
                return {"evidence_ok": False,
                        "evidence_reason": f"only {cov:.0%} of the {len(linked)} linked entities are covered by the context"}
        return {"evidence_ok": True, "evidence_reason": "sufficient"}

    return check


def check_passthrough(state: RAGState) -> dict[str, Any]:
    return {"evidence_ok": True, "evidence_reason": "check disabled"}


def make_expand_hop(deps: EngineDeps):
    def expand_hop(state: RAGState, ctx: Ctx) -> dict[str, Any]:
        return {"iteration": state["iteration"] + 1, "graph_hops": state["graph_hops"] + 1}

    return expand_hop


def route_after_check(state: RAGState) -> str:
    """Conditional (cyclic) edge: one more hop while evidence is insufficient, capped by max_iterations."""
    can_expand = (is_enabled(state, "expand_hop") and is_enabled(state, "graph")
                  and edge_on(state, "evidence_check->expand_hop")  # the cyclic edge itself can be cut
                  and bool(state.get("linked_entities")) and state["iteration"] < state["max_iterations"])
    return "expand_hop" if (not state.get("evidence_ok", True) and can_expand) else "synthesize"
