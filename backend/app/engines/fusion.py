"""Reciprocal Rank Fusion."""

from __future__ import annotations

from typing import Mapping, Sequence

from app.engines.state import Hit


def rrf(lists: Mapping[str, Sequence[Hit]], alpha: int = 60, limit: int | None = None) -> list[Hit]:
    """Fuse ranked lists: ``score(d) = sum over lists of 1 / (alpha + rank_in_list(d))``.

    Ranks are 1-based positions in each input list (list order, not the stored ``score``).
    Empty lists contribute nothing. Ties break by best single-list rank, then chunk id, so the
    result is deterministic. Each fused hit records its per-list ranks in ``Hit.ranks``.
    """
    score: dict[str, float] = {}
    ranks: dict[str, dict[str, int]] = {}
    for name, hits in lists.items():
        seen: set[str] = set()
        pos = 0
        for h in hits:
            if h.chunk_id in seen:  # a list contributes once per chunk
                continue
            seen.add(h.chunk_id)
            pos += 1
            score[h.chunk_id] = score.get(h.chunk_id, 0.0) + 1.0 / (alpha + pos)
            ranks.setdefault(h.chunk_id, {})[name] = pos
    order = sorted(score, key=lambda c: (-score[c], min(ranks[c].values()), c))
    fused = [Hit(chunk_id=c, score=score[c], source="fused", rank=i + 1, ranks=ranks[c])
             for i, c in enumerate(order)]
    return fused[:limit] if limit else fused
