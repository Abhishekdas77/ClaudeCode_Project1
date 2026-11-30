"""KPI 3 - Entity-Relation Resolution Accuracy.

*Graph build* (query independent): every gold entity is mapped to graph node(s) via its surface forms
(exact folded match; numbered provisions also match on a structured key, but only when the gold
surface carries the act, so a bare "Section 12" never matches two different acts).
  * entity resolution accuracy = gold surface links that land on their entity's node (and that node is
    not shared with a different gold entity - over-merging is an error) / all gold surface links
  * triple recall (= headline "resolution accuracy") = gold triples whose edge (right predicate) exists
    between the mapped nodes / gold triples
  * triple precision = of the built edges whose endpoints both map to gold entities, the share that is a
    gold triple. This is a LOWER BOUND: gold lists only the triples needed by the questions.
*Query time* (graph engine only): the entities linked for a question are compared with the gold entities
mentioned in the question text (P/R/F1), and the share of the question's gold triples present in the
traversed neighbourhood is reported.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

from pydantic import BaseModel, Field

from app.evaluation.gold import GoldQuestion, GoldSet, GoldTriple
from app.pipeline.graph_store import GraphFilter, GraphStore
from app.pipeline.tokenization import SectionKey, _fold, parse_section


def f1(p: float | None, r: float | None) -> float | None:
    if p is None or r is None:
        return None
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def _compatible(a: SectionKey, b: SectionKey) -> bool:
    return a.kind == b.kind and a.num == b.num and (a.act is None or b.act is None or a.act == b.act)


class GoldGraphMapper:
    """Maps gold entity ids to graph node ids (and back)."""

    def __init__(self, graph: GraphStore, gold: GoldSet) -> None:
        self.graph, self.gold = graph, gold
        nodes = graph.filter(GraphFilter()).nodes
        self._forms: dict[str, set[str]] = {}
        self._keys: dict[str, list[SectionKey]] = {}
        for n in nodes:
            forms = [n.name, *n.aliases]
            self._forms[n.id] = {_fold(f) for f in forms}
            self._keys[n.id] = [k for f in forms if (k := parse_section(f)) is not None]
        self.to_nodes: dict[str, set[str]] = {gid: self._match_entity(gid) for gid in gold.entities}
        self.to_gold: dict[str, set[str]] = defaultdict(set)
        for gid, nodes_ in self.to_nodes.items():
            for nid in nodes_:
                self.to_gold[nid].add(gid)

    def surface_nodes(self, gold_id: str, surface: str, qualified: bool) -> set[str]:
        """Nodes matching one surface form."""
        folded = _fold(surface)
        key = parse_section(surface) if qualified else None
        out = {nid for nid, forms in self._forms.items() if folded in forms}
        if key is not None and key.act is not None:
            # only act-qualified node keys count: a node's bare alias ("Section 12") must not match every act
            out |= {nid for nid, keys in self._keys.items() if any(k.act and _compatible(key, k) for k in keys)}
        return out

    def _match_entity(self, gold_id: str) -> set[str]:
        e = self.gold.entities[gold_id]
        found: set[str] = set()
        for s in e.surfaces:
            found |= self.surface_nodes(gold_id, s, qualified=(s == e.name))
        return found


# ----------------------------------------------------------------- graph build
class TripleCheck(BaseModel):
    source: str
    predicate: str
    target: str
    correct: bool
    reason: str = ""


class BuildER(BaseModel):
    """Graph-build entity/relation resolution quality."""

    entity_resolution_accuracy: float | None
    links_total: int
    links_correct: int
    over_merged_entities: list[str] = Field(default_factory=list)
    unresolved_entities: list[str] = Field(default_factory=list)
    triple_recall: float | None  # = correctly linked gold triples / gold triples
    triple_precision: float | None  # lower bound, see module docstring
    triple_f1: float | None
    gold_triples: int
    correct_triples: int
    considered_edges: int
    correct_edges: int
    triples: list[TripleCheck] = Field(default_factory=list)


def evaluate_build(graph: GraphStore, gold: GoldSet, mapper: GoldGraphMapper | None = None) -> BuildER:
    """Evaluate the built graph against gold entities and triples (over the whole gold set)."""
    m = mapper or GoldGraphMapper(graph, gold)
    nx_graph = graph.to_networkx()
    edges = {(u, d["predicate"], v) for u, v, d in nx_graph.edges(data=True)}

    # --- surface links
    correct = total = 0
    over_merged: set[str] = set()
    unresolved: list[str] = []
    for gid, ent in gold.entities.items():
        nodes = m.to_nodes[gid]
        if not nodes:
            unresolved.append(gid)
        # a node reached by this entity that also belongs to another gold entity = merge error
        shared = {n for n in nodes if len(m.to_gold[n]) > 1}
        if shared:
            over_merged.add(gid)
        counts: dict[str, int] = defaultdict(int)
        per_surface = {s: m.surface_nodes(gid, s, qualified=(s == ent.name)) for s in ent.surfaces}
        for ns in per_surface.values():
            for n in ns:
                counts[n] += 1
        main = max(counts, key=lambda n: (counts[n], n)) if counts else None
        for s in ent.surfaces:
            total += 1
            if main is not None and main in per_surface[s] and main not in shared:
                correct += 1

    # --- triples
    checks: list[TripleCheck] = []
    gold_node_triples: set[tuple[str, str, str]] = set()
    for t in gold.unique_triples:
        S, T = m.to_nodes.get(t.source, set()), m.to_nodes.get(t.target, set())
        gold_node_triples |= {(s, t.predicate, x) for s in S for x in T}
        ok = any((s, t.predicate, x) in edges for s in S for x in T)
        reason = "" if ok else ("source entity not in graph" if not S else "target entity not in graph" if not T
                                else "no edge with this predicate between the resolved nodes")
        checks.append(TripleCheck(source=t.source, predicate=t.predicate, target=t.target, correct=ok, reason=reason))
    mapped = set(m.to_gold)
    considered = {e for e in edges if e[0] in mapped and e[2] in mapped}
    good = considered & gold_node_triples
    n_ok = sum(c.correct for c in checks)
    recall = n_ok / len(checks) if checks else None
    precision = len(good) / len(considered) if considered else None
    return BuildER(
        entity_resolution_accuracy=(correct / total) if total else None, links_total=total, links_correct=correct,
        over_merged_entities=sorted(over_merged), unresolved_entities=sorted(unresolved),
        triple_recall=recall, triple_precision=precision, triple_f1=f1(precision, recall),
        gold_triples=len(checks), correct_triples=n_ok, considered_edges=len(considered), correct_edges=len(good),
        triples=checks)


# ------------------------------------------------------------------ query time
class QueryER(BaseModel):
    """Query-time entity linking and triple coverage for one question (graph engine)."""

    expected: list[str]
    predicted: list[str]
    precision: float | None
    recall: float | None
    f1: float | None
    triple_coverage: float | None
    triples_covered: int
    triples_total: int


def gold_entities_in_text(text: str, gold: GoldSet) -> set[str]:
    """Gold entities whose surface form occurs (whole phrase) in ``text``."""
    hay = f" {_fold(text)} "
    return {gid for gid, e in gold.entities.items() if any(len(_fold(s)) >= 2 and f" {_fold(s)} " in hay for s in e.surfaces)}


def evaluate_query_er(question: GoldQuestion, linked_nodes: Iterable[str], graph: GraphStore, gold: GoldSet,
                      mapper: GoldGraphMapper, hops: int) -> QueryER | None:
    """Query-time ER for one question; ``None`` when nothing in the question is a gold entity."""
    expected = gold_entities_in_text(question.question, gold)
    linked = list(linked_nodes)
    predicted = {g for n in linked for g in mapper.to_gold.get(n, ())}
    p = len(predicted & expected) / len(predicted) if predicted else (None if expected else None)
    r = len(predicted & expected) / len(expected) if expected else None
    if not expected:
        return None
    if predicted == set():
        p = 0.0
    hood = graph.neighbors(linked, k_hops=hops) if linked else None
    reached = {(e.source, e.predicate, e.target) for e in hood.edges} if hood else set()
    covered = 0
    for t in question.gold_triples:
        S, T = mapper.to_nodes.get(t.source, set()), mapper.to_nodes.get(t.target, set())
        covered += any((s, t.predicate, x) in reached for s in S for x in T)
    total = len(question.gold_triples)
    return QueryER(expected=sorted(expected), predicted=sorted(predicted), precision=p, recall=r, f1=f1(p, r),
                   triple_coverage=(covered / total) if total else None, triples_covered=covered, triples_total=total)
