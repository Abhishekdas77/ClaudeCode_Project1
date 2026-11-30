"""Step 5a: graph store interface, NetworkX implementation and a Neo4j stub.

Nodes are canonical entities (with aliases and the chunks that mention them); edges are
typed relations carrying evidence chunk ids. The ``GraphStore`` interface is what the
retrievers and the UI depend on, so Neo4j can replace NetworkX later without other changes.

:class:`GraphFilter` is the runtime form of the Tab-2 "select / unselect node / edge" state:
allow-lists (``None`` = no restriction) and block-lists; an edge is visible only if the edge
*and both of its endpoints* pass.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from abc import ABC, abstractmethod
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any, Iterable, Literal

import networkx as nx
from pydantic import BaseModel, Field

Direction = Literal["out", "in", "both"]


# ------------------------------------------------------------------ models
class GraphNode(BaseModel):
    """A canonical entity."""

    id: str
    name: str
    type: str
    aliases: list[str] = Field(default_factory=list)
    chunk_ids: list[str] = Field(default_factory=list)


class GraphEdge(BaseModel):
    """A typed relation (Entity -> Relation -> Target) with evidence."""

    id: str
    source: str
    target: str
    predicate: str
    evidence_chunk_ids: list[str] = Field(default_factory=list)
    confidence: float = 1.0


class GraphData(BaseModel):
    """A set of nodes and edges."""

    nodes: list[GraphNode] = Field(default_factory=list)
    edges: list[GraphEdge] = Field(default_factory=list)


class Neighborhood(GraphData):
    """Result of a k-hop expansion: ``hops[node_id]`` is the distance from the nearest seed."""

    seeds: list[str] = Field(default_factory=list)
    hops: dict[str, int] = Field(default_factory=dict)


class GraphPath(BaseModel):
    """A path between two nodes: ``nodes`` has ``len(edges) + 1`` items."""

    nodes: list[str]
    edges: list[GraphEdge]

    @property
    def length(self) -> int:
        return len(self.edges)


class GraphFilter(BaseModel):
    """Selection state for nodes/edges (see module docstring)."""

    node_ids: set[str] | None = None
    entity_types: set[str] | None = None
    predicates: set[str] | None = None
    edge_ids: set[str] | None = None
    blocked_node_ids: set[str] = Field(default_factory=set)
    blocked_edge_ids: set[str] = Field(default_factory=set)
    min_confidence: float = 0.0

    def allows_node(self, n: GraphNode) -> bool:
        """True if the node passes every node-level rule."""
        return (n.id not in self.blocked_node_ids
                and (self.node_ids is None or n.id in self.node_ids)
                and (self.entity_types is None or n.type in self.entity_types))

    def allows_edge(self, e: GraphEdge) -> bool:
        """True if the edge itself passes (endpoints are checked separately)."""
        return (e.id not in self.blocked_edge_ids
                and (self.edge_ids is None or e.id in self.edge_ids)
                and (self.predicates is None or e.predicate in self.predicates)
                and e.confidence >= self.min_confidence)


def edge_id(source: str, predicate: str, target: str) -> str:
    """Deterministic edge id."""
    return "e_" + hashlib.sha1(f"{source}|{predicate}|{target}".encode()).hexdigest()[:10]


def chunk_doc_id(chunk_id: str) -> str:
    """Document id encoded in a chunk id (``<doc_id>#p..``)."""
    return chunk_id.split("#", 1)[0]


# --------------------------------------------------------------- interface
class GraphStore(ABC):
    """Storage-agnostic knowledge-graph interface."""

    @abstractmethod
    def add_entity(self, entity_id: str, name: str, type: str, aliases: Iterable[str] = (),
                   chunk_ids: Iterable[str] = ()) -> None:
        """Insert an entity or merge aliases/chunk ids into an existing one."""

    @abstractmethod
    def add_relation(self, source: str, predicate: str, target: str, evidence_chunk_ids: Iterable[str] = (),
                     confidence: float = 1.0) -> str:
        """Insert a relation (merging evidence if it exists) and return its edge id."""

    @abstractmethod
    def add_graph(self, graph: Any) -> None:
        """Bulk-add a ``NormalisedGraph`` (entities with mentions + relations)."""

    @abstractmethod
    def get_node(self, node_id: str) -> GraphNode | None: ...

    @abstractmethod
    def get_edge(self, edge_id_: str) -> GraphEdge | None: ...

    @abstractmethod
    def adjacency(self, node_id: str, flt: GraphFilter | None = None) -> list[tuple[str, str, str]]:
        """Outgoing ``(predicate, target_id, edge_id)`` triples of a node."""

    @abstractmethod
    def neighbors(self, node_ids: Iterable[str], k_hops: int = 1, direction: Direction = "both",
                  flt: GraphFilter | None = None) -> Neighborhood:
        """Nodes/edges within ``k_hops`` of the seeds (seeds included, hop 0)."""

    @abstractmethod
    def subgraph(self, node_ids: Iterable[str]) -> GraphData:
        """Induced subgraph on ``node_ids``."""

    @abstractmethod
    def shortest_paths(self, source: str, target: str, max_length: int | None = None,
                       limit: int = 3, flt: GraphFilter | None = None) -> list[GraphPath]:
        """Up to ``limit`` shortest paths (edge direction ignored for reachability)."""

    @abstractmethod
    def filter(self, flt: GraphFilter) -> GraphData:
        """Nodes and edges visible under a selection."""

    @abstractmethod
    def export_json(self, flt: GraphFilter | None = None, max_nodes: int | None = None) -> dict[str, Any]:
        """UI payload: ``{"nodes": [...], "links": [...], "truncated": bool}``."""

    @abstractmethod
    def find_nodes(self, text: str) -> list[str]:
        """Entity linking: ids of nodes whose name/alias occurs in ``text``."""

    @abstractmethod
    def chunks_for_nodes(self, node_ids: Iterable[str], include_edge_evidence: bool = True) -> dict[str, int]:
        """Map ``chunk_id -> support count`` for the nodes (mentions + incident-edge evidence)."""

    @abstractmethod
    def nodes_for_chunk(self, chunk_id: str) -> list[str]:
        """Entity ids mentioned in a chunk."""

    @abstractmethod
    def stats(self) -> dict[str, Any]: ...

    @abstractmethod
    def to_networkx(self) -> nx.MultiDiGraph:
        """Underlying graph for algorithms such as Node2Vec."""

    @abstractmethod
    def save(self, path: Path | str) -> None: ...

    @abstractmethod
    def load(self, path: Path | str) -> None: ...


# ---------------------------------------------------------------- networkx
def _fold(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s/\-.()]", " ", text.lower())).strip()


class NetworkXGraphStore(GraphStore):
    """In-memory ``MultiDiGraph`` store persisted as JSON."""

    def __init__(self) -> None:
        self.g: nx.MultiDiGraph = nx.MultiDiGraph()
        self._by_chunk: dict[str, set[str]] = defaultdict(set)

    # -- conversion helpers --------------------------------------------
    def _node(self, nid: str) -> GraphNode:
        d = self.g.nodes[nid]
        return GraphNode(id=nid, name=d["name"], type=d["type"], aliases=sorted(d["aliases"]),
                         chunk_ids=sorted(d["chunk_ids"]))

    def _edge(self, u: str, v: str, key: str) -> GraphEdge:
        d = self.g.edges[u, v, key]
        return GraphEdge(id=key, source=u, target=v, predicate=d["predicate"],
                         evidence_chunk_ids=sorted(d["evidence"]), confidence=d["confidence"])

    def _node_ok(self, nid: str, flt: GraphFilter | None) -> bool:
        return flt is None or flt.allows_node(self._node(nid))

    def _edges_of(self, nid: str, direction: Direction, flt: GraphFilter | None) -> list[tuple[GraphEdge, str]]:
        """Visible incident edges of ``nid`` as ``(edge, other_endpoint)``."""
        found: list[tuple[GraphEdge, str]] = []
        if direction in ("out", "both"):
            found += [(self._edge(u, v, k), v) for u, v, k in self.g.out_edges(nid, keys=True)]
        if direction in ("in", "both"):
            found += [(self._edge(u, v, k), u) for u, v, k in self.g.in_edges(nid, keys=True)]
        return [(e, o) for e, o in found
                if (flt is None or flt.allows_edge(e)) and self._node_ok(o, flt)]

    # -- writes ---------------------------------------------------------
    def add_entity(self, entity_id: str, name: str, type: str, aliases: Iterable[str] = (),
                   chunk_ids: Iterable[str] = ()) -> None:
        if entity_id not in self.g:
            self.g.add_node(entity_id, name=name, type=type, aliases=set(), chunk_ids=set())
        node = self.g.nodes[entity_id]
        node["aliases"].update(a for a in aliases if a and a != node["name"])
        for c in chunk_ids:
            node["chunk_ids"].add(c)
            self._by_chunk[c].add(entity_id)

    def add_relation(self, source: str, predicate: str, target: str, evidence_chunk_ids: Iterable[str] = (),
                     confidence: float = 1.0) -> str:
        for n in (source, target):
            if n not in self.g:
                raise KeyError(f"unknown entity {n!r}; add_entity first")
        key = edge_id(source, predicate, target)
        if self.g.has_edge(source, target, key):
            d = self.g.edges[source, target, key]
            d["evidence"].update(evidence_chunk_ids)
            d["confidence"] = max(d["confidence"], confidence)
        else:
            self.g.add_edge(source, target, key=key, predicate=predicate,
                            evidence=set(evidence_chunk_ids), confidence=confidence)
        return key

    def add_graph(self, graph: Any) -> None:
        for e in graph.entities:
            self.add_entity(e["entity_id"], e["name"], e["type"], e.get("aliases", []),
                            [m["chunk_id"] for m in e.get("mentions", [])])
        for r in graph.relations:
            self.add_relation(r.source_id, r.relation, r.target_id, r.evidence_chunk_ids)

    # -- reads ----------------------------------------------------------
    def get_node(self, node_id: str) -> GraphNode | None:
        return self._node(node_id) if node_id in self.g else None

    def get_edge(self, edge_id_: str) -> GraphEdge | None:
        for u, v, k in self.g.edges(keys=True):
            if k == edge_id_:
                return self._edge(u, v, k)
        return None

    def adjacency(self, node_id: str, flt: GraphFilter | None = None) -> list[tuple[str, str, str]]:
        if node_id not in self.g:
            return []
        return sorted((e.predicate, o, e.id) for e, o in self._edges_of(node_id, "out", flt))

    def neighbors(self, node_ids: Iterable[str], k_hops: int = 1, direction: Direction = "both",
                  flt: GraphFilter | None = None) -> Neighborhood:
        seeds = [n for n in dict.fromkeys(node_ids) if n in self.g and self._node_ok(n, flt)]
        hops = {n: 0 for n in seeds}
        edges: dict[str, GraphEdge] = {}
        frontier = deque(seeds)
        while frontier:
            cur = frontier.popleft()
            if hops[cur] >= k_hops:
                continue
            for e, other in self._edges_of(cur, direction, flt):
                edges[e.id] = e
                if other not in hops:
                    hops[other] = hops[cur] + 1
                    frontier.append(other)
        # edges between already-reached nodes at the boundary are included too
        for n in list(hops):
            for e, other in self._edges_of(n, direction, flt):
                if other in hops:
                    edges.setdefault(e.id, e)
        return Neighborhood(nodes=[self._node(n) for n in sorted(hops, key=lambda x: (hops[x], x))],
                            edges=sorted(edges.values(), key=lambda e: e.id), seeds=seeds, hops=hops)

    def subgraph(self, node_ids: Iterable[str]) -> GraphData:
        keep = {n for n in node_ids if n in self.g}
        edges = [self._edge(u, v, k) for u, v, k in self.g.edges(keys=True) if u in keep and v in keep]
        return GraphData(nodes=[self._node(n) for n in sorted(keep)], edges=sorted(edges, key=lambda e: e.id))

    def shortest_paths(self, source: str, target: str, max_length: int | None = None,
                       limit: int = 3, flt: GraphFilter | None = None) -> list[GraphPath]:
        if source not in self.g or target not in self.g:
            return []
        view = nx.Graph()
        by_pair: dict[frozenset[str], list[GraphEdge]] = defaultdict(list)
        for n in self.g.nodes:
            if self._node_ok(n, flt):
                view.add_node(n)
        for u, v, k in self.g.edges(keys=True):
            e = self._edge(u, v, k)
            if u in view and v in view and u != v and (flt is None or flt.allows_edge(e)):
                view.add_edge(u, v)
                by_pair[frozenset((u, v))].append(e)
        if source not in view or target not in view:
            return []
        if source == target:
            return [GraphPath(nodes=[source], edges=[])]
        try:
            paths = nx.all_shortest_paths(view, source, target)
            out: list[GraphPath] = []
            for p in paths:
                if max_length is not None and len(p) - 1 > max_length:
                    return []
                steps = [sorted(by_pair[frozenset(pair)], key=lambda e: e.id)[0] for pair in zip(p, p[1:])]
                out.append(GraphPath(nodes=list(p), edges=steps))
                if len(out) >= limit:
                    break
            return out
        except nx.NetworkXNoPath:
            return []

    def filter(self, flt: GraphFilter) -> GraphData:
        nodes = [self._node(n) for n in sorted(self.g.nodes) if self._node_ok(n, flt)]
        ok = {n.id for n in nodes}
        edges = [e for u, v, k in self.g.edges(keys=True)
                 if u in ok and v in ok and flt.allows_edge(e := self._edge(u, v, k))]
        return GraphData(nodes=nodes, edges=sorted(edges, key=lambda e: e.id))

    def export_json(self, flt: GraphFilter | None = None, max_nodes: int | None = None) -> dict[str, Any]:
        data = self.filter(flt or GraphFilter())
        degree = Counter()
        for e in data.edges:
            degree[e.source] += 1
            degree[e.target] += 1
        nodes = sorted(data.nodes, key=lambda n: (-degree[n.id], n.id))
        truncated = max_nodes is not None and len(nodes) > max_nodes
        if truncated:
            nodes = nodes[:max_nodes]
        keep = {n.id for n in nodes}
        community = self._communities(keep)
        return {
            "nodes": [{"id": n.id, "label": n.name, "type": n.type, "aliases": n.aliases,
                       "degree": degree[n.id], "doc_ids": sorted({chunk_doc_id(c) for c in n.chunk_ids}),
                       "chunk_count": len(n.chunk_ids), "community": community.get(n.id, 0)} for n in nodes],
            "links": [{"id": e.id, "source": e.source, "target": e.target, "predicate": e.predicate,
                       "confidence": e.confidence, "evidence_chunk_ids": e.evidence_chunk_ids}
                      for e in data.edges if e.source in keep and e.target in keep],
            "truncated": truncated,
        }

    def _communities(self, keep: set[str]) -> dict[str, int]:
        """Community id per node, computed once on the FULL graph and cached (~0.4 s at 2,000 nodes).

        A node therefore keeps its community when a view filter hides other nodes, and repeated
        exports are cheap. The cache key changes whenever the structure does (graph object, node or edge count).
        """
        sig = (id(self.g), self.g.number_of_nodes(), self.g.number_of_edges())
        if getattr(self, "_comm_sig", None) != sig:
            h = nx.Graph(self.g.to_undirected())
            comms = nx.community.greedy_modularity_communities(h) if h.number_of_edges() else []
            self._comm_cache = {n: i for i, c in enumerate(comms) for n in c}
            self._comm_sig = sig
        return {n: c for n, c in self._comm_cache.items() if n in keep}

    def find_nodes(self, text: str) -> list[str]:
        hay = f" {_fold(text)} "
        hits: list[tuple[int, str]] = []
        for nid, d in self.g.nodes(data=True):
            forms = [d["name"], *d["aliases"]]
            for f in forms:
                ff = _fold(f)
                if len(ff) >= 2 and f" {ff} " in hay:
                    hits.append((len(ff), nid))
                    break
        return [nid for _, nid in sorted(hits, key=lambda x: (-x[0], x[1]))]

    def chunks_for_nodes(self, node_ids: Iterable[str], include_edge_evidence: bool = True) -> dict[str, int]:
        counts: Counter[str] = Counter()
        for n in node_ids:
            if n not in self.g:
                continue
            counts.update(self.g.nodes[n]["chunk_ids"])
            if include_edge_evidence:
                for _, _, d in list(self.g.out_edges(n, data=True)) + list(self.g.in_edges(n, data=True)):
                    counts.update(d["evidence"])
        return dict(counts.most_common())

    def nodes_for_chunk(self, chunk_id: str) -> list[str]:
        return sorted(self._by_chunk.get(chunk_id, ()))

    def stats(self) -> dict[str, Any]:
        # Memoised on the structure signature (graph object, node count, edge count): connected components cost
        # ~100 ms at 2,000 nodes and this is read by every /health poll and /graph request.
        sig = (id(self.g), self.g.number_of_nodes(), self.g.number_of_edges())
        if getattr(self, "_stats_sig", None) != sig:
            und = nx.Graph(self.g.to_undirected())
            self._stats_cache = {
                "nodes": self.g.number_of_nodes(), "edges": self.g.number_of_edges(),
                "by_type": dict(Counter(d["type"] for _, d in self.g.nodes(data=True))),
                "by_predicate": dict(Counter(d["predicate"] for _, _, d in self.g.edges(data=True))),
                "components": nx.number_connected_components(und) if und.number_of_nodes() else 0,
            }
            self._stats_sig = sig
        return copy.deepcopy(self._stats_cache)

    def to_networkx(self) -> nx.MultiDiGraph:
        return self.g

    # -- persistence ----------------------------------------------------
    def save(self, path: Path | str) -> None:
        payload = {
            "version": 1,
            "nodes": [self._node(n).model_dump() for n in sorted(self.g.nodes)],
            "edges": [self._edge(u, v, k).model_dump() for u, v, k in sorted(self.g.edges(keys=True), key=lambda t: t[2])],
        }
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(p)

    def load(self, path: Path | str) -> None:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        self.g = nx.MultiDiGraph()
        self._by_chunk = defaultdict(set)
        for n in payload["nodes"]:
            self.add_entity(n["id"], n["name"], n["type"], n["aliases"], n["chunk_ids"])
        for e in payload["edges"]:
            self.add_relation(e["source"], e["predicate"], e["target"], e["evidence_chunk_ids"], e["confidence"])

    def restore(self, snapshot: nx.MultiDiGraph) -> None:
        """Replace the graph with a copy taken earlier (``to_networkx().copy()``); rebuilds the chunk index."""
        self.g = snapshot
        self._by_chunk = defaultdict(set)
        for n, d in self.g.nodes(data=True):
            for c in d["chunk_ids"]:
                self._by_chunk[c].add(n)

    @classmethod
    def from_file(cls, path: Path | str) -> "NetworkXGraphStore":
        """Load a store from a JSON file."""
        store = cls()
        store.load(path)
        return store


# -------------------------------------------------------------------- neo4j
class Neo4jGraphStore(GraphStore):
    """Placeholder with the same interface; not implemented yet.

    Intended mapping: ``(:Entity {id,name,type,aliases,chunk_ids})-[:REL {id,predicate,
    evidence_chunk_ids,confidence}]->(:Entity)`` with Cypher for k-hop expansion
    (``MATCH p=(s)-[*1..k]-(t)``) and ``shortestPath``.
    """

    def __init__(self, uri: str = "bolt://localhost:7687", user: str = "neo4j", password: str = "") -> None:
        self.uri, self.user, self._password = uri, user, password

    def _todo(self, *_: Any, **__: Any) -> Any:
        raise NotImplementedError("Neo4jGraphStore is a stub; use NetworkXGraphStore (GRAPH_BACKEND=networkx)")

    add_entity = add_relation = add_graph = get_node = get_edge = adjacency = neighbors = _todo
    subgraph = shortest_paths = filter = export_json = find_nodes = chunks_for_nodes = _todo
    nodes_for_chunk = stats = to_networkx = save = load = _todo
