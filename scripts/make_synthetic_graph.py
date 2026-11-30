"""Build a synthetic knowledge graph index for load / rendering tests (no models, no LLM).

    python scripts/make_synthetic_graph.py OUT_DIR [--nodes 2000] [--seed 7]
    python -m app.cli serve --index OUT_DIR --offline-llm

Entities use the real type and relation vocabularies, are spread over 3 practice areas and ~N/40
communities (dense inside, sparse between), with heavy-tailed degrees. Every entity and relation has
evidence chunks, so the Tab 2 detail panel works. The chunk text says SYNTHETIC; the vector index is
left empty, so chat finds no evidence: this index is for the graph tab only.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from langchain_core.documents import Document  # noqa: E402

from app.pipeline.entity_extraction import ENTITY_TYPES, RELATION_VOCAB  # noqa: E402
from app.pipeline.graph_store import NetworkXGraphStore  # noqa: E402
from app.pipeline.indexer import IndexPaths  # noqa: E402
from app.pipeline.vector_store import ChunkStore  # noqa: E402

AREAS = ("tax", "grc", "deal")


def build(out: Path, n_nodes: int, seed: int) -> tuple[int, int, int]:
    rnd = random.Random(seed)
    paths = IndexPaths(out)
    out.mkdir(parents=True, exist_ok=True)
    n_docs = max(3, n_nodes // 40)
    chunks, chunk_ids = [], []
    for d in range(n_docs):
        area = AREAS[d % 3]
        for p in range(1, 4):
            cid = f"SYN_{area}_{d:03d}#p{p}-0-{d:04x}{p:04x}"[:60]
            chunk_ids.append((cid, d))
            chunks.append(Document(page_content=f"SYNTHETIC SAMPLE passage {p} of document {d} ({area}). " * 6,
                                   metadata={"chunk_id": cid, "doc_id": f"SYN_{area}_{d:03d}", "page": p,
                                             "section": f"Clause {d}.{p}", "sections": [f"Clause {d}.{p}"],
                                             "practice_area": area, "filename": f"SYN_{area}_{d:03d}.pdf",
                                             "token_count": 120}))
    store = ChunkStore(paths.chunks_db)
    store.upsert(chunks, {})
    store.close()

    g = NetworkXGraphStore()
    n_comm = max(2, n_nodes // 40)
    members: list[list[str]] = [[] for _ in range(n_comm)]
    weights = [1 / (i + 1) ** 0.7 for i in range(len(ENTITY_TYPES))]
    for i in range(n_nodes):
        t = rnd.choices(ENTITY_TYPES, weights)[0]
        c = rnd.randrange(n_comm)
        nid = f"ent-{i:05d}"
        cids = [rnd.choice([x for x, d in chunk_ids if d % n_comm == c % n_docs] or [chunk_ids[0][0]]) for _ in range(rnd.randint(1, 3))]
        aliases = [f"alias {i}a"] if rnd.random() < 0.4 else []
        g.add_entity(nid, f"{t.split('/')[0]} {i}", t, aliases, cids)
        members[c].append(nid)
    n_edges = 0
    for ms in members:
        for i, a in enumerate(ms):  # preferential-ish attachment inside the community
            for _ in range(rnd.choice([1, 1, 2, 3])):
                b = ms[int(rnd.random() ** 2 * i)] if i else None
                if b and b != a:
                    cid = rnd.choice(chunk_ids)[0]
                    g.add_relation(a, rnd.choice(RELATION_VOCAB), b, [cid])
                    n_edges += 1
    for _ in range(n_nodes // 10):  # sparse bridges between communities
        a, b = rnd.choice(rnd.choice(members) or ["ent-00000"]), rnd.choice(rnd.choice(members) or ["ent-00001"])
        if a != b:
            g.add_relation(a, rnd.choice(RELATION_VOCAB), b, [rnd.choice(chunk_ids)[0]])
            n_edges += 1
    g.save(paths.graph)
    return n_nodes, g.stats()["edges"], len(chunks)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--nodes", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    n, e, c = build(a.out, a.nodes, a.seed)
    print(f"wrote {n} entities, {e} relations, {c} chunks to {a.out}")


if __name__ == "__main__":
    main()
