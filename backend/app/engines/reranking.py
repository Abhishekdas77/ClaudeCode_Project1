"""Rerankers: bge cross-encoder (local) or LLM-based, behind one interface."""

from __future__ import annotations

import json
import re
from typing import Any, Protocol, Sequence

from langchain_core.messages import HumanMessage, SystemMessage

DEFAULT_RERANKER = "BAAI/bge-reranker-base"


class Reranker(Protocol):
    """Score candidate passages for a query. ``uses_llm`` decides which timing bucket is used."""

    uses_llm: bool

    def rerank(self, query: str, candidates: Sequence[tuple[str, str]], top_n: int) -> list[tuple[str, float]]:
        """``candidates`` are ``(chunk_id, text)``; returns the best ``top_n`` ``(chunk_id, score)``."""
        ...


class CrossEncoderReranker:
    """``BAAI/bge-reranker-*`` cross-encoder via sentence-transformers (loaded lazily)."""

    uses_llm = False

    def __init__(self, model_name: str = DEFAULT_RERANKER, model: Any | None = None, batch_size: int = 16,
                 max_length: int = 512) -> None:
        self.model_name, self._model, self.batch_size, self.max_length = model_name, model, batch_size, max_length

    @property
    def model(self) -> Any:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name, max_length=self.max_length)
        return self._model

    def rerank(self, query: str, candidates: Sequence[tuple[str, str]], top_n: int) -> list[tuple[str, float]]:
        if not candidates:
            return []
        scores = self.model.predict([(query, text) for _, text in candidates], batch_size=self.batch_size,
                                    show_progress_bar=False)
        ranked = sorted(zip((c for c, _ in candidates), (float(s) for s in scores)), key=lambda t: (-t[1], t[0]))
        return ranked[:top_n]


class LLMReranker:
    """Asks the LLM to order the candidates; falls back to the input order if parsing fails."""

    uses_llm = True

    def __init__(self, llm: Any, max_chars: int = 700) -> None:
        self.llm, self.max_chars = llm, max_chars

    def rerank(self, query: str, candidates: Sequence[tuple[str, str]], top_n: int) -> list[tuple[str, float]]:
        if not candidates:
            return []
        listing = "\n\n".join(f"[{i}] {text[:self.max_chars]}" for i, (_, text) in enumerate(candidates, start=1))
        resp = self.llm.invoke([
            SystemMessage(content="You rank passages by how directly they help answer the question. "
                                  "Reply with ONLY a JSON list of passage numbers, best first, e.g. [3,1,2]."),
            HumanMessage(content=f"Question: {query}\n\nPassages:\n{listing}")])
        text = resp.content if isinstance(resp.content, str) else " ".join(
            b.get("text", "") for b in resp.content if isinstance(b, dict))
        order: list[int] = []
        try:
            m = re.search(r"\[[\d,\s]*\]", text)
            order = [int(x) for x in json.loads(m.group(0))] if m else []
        except (ValueError, json.JSONDecodeError):
            order = []
        seen: set[int] = set()
        ids: list[int] = []
        for n in order:
            if 1 <= n <= len(candidates) and (n - 1) not in seen:
                seen.add(n - 1)
                ids.append(n - 1)
        ids += [i for i in range(len(candidates)) if i not in seen]  # unmentioned keep input order
        n = len(ids)
        return [(candidates[i][0], float(n - pos)) for pos, i in enumerate(ids[:top_n])]
