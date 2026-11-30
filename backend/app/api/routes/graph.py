"""GET /graph, POST /graph/selection."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from fastapi.responses import JSONResponse

from app.api.context import AppContext
from app.api.deps import get_ctx
from app.api.errors import ApiError
from app.api.schemas import (ChunkRef, EdgeDetail, EntityRef, NodeDetail, NodeRelation, PracticeArea,
                             SelectionRequest)
from app.pipeline.graph_store import GraphFilter, chunk_doc_id

router = APIRouter(tags=["graph"])


EVIDENCE_LIMIT = 20
RELATION_LIMIT = 200
SNIPPET_CHARS = 300


def _node_areas(ctx: AppContext) -> dict[str, set[str]]:
    area_of = ctx.indexer.chunk_store.chunk_areas()
    g = ctx.indexer.graph
    return {n.id: {area_of[c] for c in n.chunk_ids if c in area_of} for n in g.filter(GraphFilter()).nodes}


@router.get("/graph")
def get_graph(
    practice_area: PracticeArea | None = Query(None, description="only entities mentioned in this practice area"),
    entity_types: list[str] | None = Query(None),
    predicates: list[str] | None = Query(None),
    min_confidence: float = Query(0.0, ge=0, le=1),
    limit: int | None = Query(None, ge=1, le=5000, description="max nodes (highest degree first)"),
    selected_only: bool = Query(False, description="restrict to the current selection"),
    ctx: AppContext = Depends(get_ctx),
):
    """Knowledge graph for the 3D canvas: nodes (type, degree, aliases, areas) and typed edges."""
    graph = ctx.indexer.graph
    areas = _node_areas(ctx)
    allowed = None
    if practice_area:
        allowed = {n for n, a in areas.items() if practice_area in a}
    sel = ctx.selection
    if selected_only and sel.node_ids:
        allowed = set(sel.node_ids) if allowed is None else allowed & set(sel.node_ids)
    flt = GraphFilter(node_ids=allowed, entity_types=set(entity_types) if entity_types else None,
                      predicates=set(predicates) if predicates else None, min_confidence=min_confidence,
                      edge_ids=set(sel.edge_ids) if selected_only and sel.edge_ids else None)
    out = graph.export_json(flt, max_nodes=limit)
    selected_n, selected_e = set(sel.node_ids), set(sel.edge_ids)
    for n in out["nodes"]:
        n["practice_areas"] = sorted(a for a in areas.get(n["id"], set()) if a)
        n["selected"] = n["id"] in selected_n
    for e in out["links"]:
        e["selected"] = e["id"] in selected_e
    out["stats"] = graph.stats()
    out["selection"] = {"node_ids": sel.node_ids, "edge_ids": sel.edge_ids, "apply_to_retrieval": sel.apply_to_retrieval}
    return JSONResponse(out)  # plain dict of JSON types: skip FastAPI's per-item jsonable_encoder (slow at 1 MB)


@router.get("/graph/selection")
def get_selection(ctx: AppContext = Depends(get_ctx)):
    s = ctx.selection
    return {"node_ids": s.node_ids, "edge_ids": s.edge_ids, "apply_to_retrieval": s.apply_to_retrieval}


@router.post("/graph/selection")
def set_selection(body: SelectionRequest, ctx: AppContext = Depends(get_ctx)):
    """Set the active node/edge filter. Chat runs apply it to entity linking and graph traversal
    (``use_selection`` on the chat request, ``apply_to_retrieval`` here). Empty lists clear it."""
    graph = ctx.indexer.graph
    data = graph.filter(GraphFilter())
    unknown_n = sorted(set(body.node_ids) - {n.id for n in data.nodes})
    unknown_e = sorted(set(body.edge_ids) - {e.id for e in data.edges})
    if unknown_n or unknown_e:
        raise ApiError(422, "unknown_ids", "selection references nodes/edges that are not in the graph",
                       {"nodes": unknown_n[:50], "edges": unknown_e[:50]})
    s = ctx.selection
    s.node_ids, s.edge_ids = list(dict.fromkeys(body.node_ids)), list(dict.fromkeys(body.edge_ids))
    s.apply_to_retrieval = body.apply_to_retrieval
    return {"node_ids": s.node_ids, "edge_ids": s.edge_ids, "apply_to_retrieval": s.apply_to_retrieval,
            "active": bool(s.node_ids or s.edge_ids)}


def _chunk_refs(ctx: AppContext, chunk_ids: list[str]) -> list[ChunkRef]:
    refs = []
    for doc in ctx.indexer.chunk_store.get_many(chunk_ids[:EVIDENCE_LIMIT]):
        m = doc.metadata
        text = " ".join(doc.page_content.split())
        refs.append(ChunkRef(chunk_id=m["chunk_id"], doc_id=m["doc_id"], filename=m.get("filename"), page=m.get("page"),
                             section=m.get("section") or next(iter(m.get("sections") or []), None),
                             practice_area=m.get("practice_area"),
                             snippet=text[:SNIPPET_CHARS] + ("..." if len(text) > SNIPPET_CHARS else "")))
    return refs


def _entity(ctx: AppContext, node_id: str) -> EntityRef:
    n = ctx.indexer.graph.get_node(node_id)
    return EntityRef(id=node_id, label=n.name if n else node_id, type=n.type if n else "unknown")


@router.get("/graph/nodes/{node_id}", response_model=NodeDetail)
def get_node(node_id: str, ctx: AppContext = Depends(get_ctx)):
    """Entity details: aliases, every relation (capped), and the chunks that mention it."""
    graph = ctx.indexer.graph
    node = graph.get_node(node_id)
    if node is None:
        raise ApiError(404, "node_not_found", f"no entity {node_id!r}")
    hood = graph.neighbors([node_id], 1, "both")
    names = {n.id: n for n in hood.nodes}
    rels = []
    for e in hood.edges:
        if node_id not in (e.source, e.target):
            continue  # neighbours() returns the whole 1-hop subgraph, including edges BETWEEN neighbours
        out = e.source == node_id
        other = names.get(e.target if out else e.source)
        if other is None:
            continue
        rels.append(NodeRelation(edge_id=e.id, direction="out" if out else "in", predicate=e.predicate,
                                 confidence=e.confidence, other=EntityRef(id=other.id, label=other.name, type=other.type)))
    area_of = ctx.indexer.chunk_store.chunk_areas()
    return NodeDetail(
        id=node.id, label=node.name, type=node.type, aliases=node.aliases, degree=len(rels),
        doc_ids=sorted({chunk_doc_id(c) for c in node.chunk_ids}),
        practice_areas=sorted({area_of[c] for c in node.chunk_ids if c in area_of}),
        relations=sorted(rels, key=lambda r: (r.predicate, r.other.label))[:RELATION_LIMIT],
        evidence=_chunk_refs(ctx, node.chunk_ids), evidence_total=len(node.chunk_ids))


@router.get("/graph/edges/{edge_id}", response_model=EdgeDetail)
def get_edge(edge_id: str, ctx: AppContext = Depends(get_ctx)):
    """Relation details: endpoints, confidence and the chunks that evidence it."""
    e = ctx.indexer.graph.get_edge(edge_id)
    if e is None:
        raise ApiError(404, "edge_not_found", f"no relation {edge_id!r}")
    return EdgeDetail(id=e.id, source=_entity(ctx, e.source), target=_entity(ctx, e.target), predicate=e.predicate,
                      confidence=e.confidence, evidence=_chunk_refs(ctx, e.evidence_chunk_ids),
                      evidence_total=len(e.evidence_chunk_ids))
