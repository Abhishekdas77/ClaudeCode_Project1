"""OFFLINE stand-ins used when no LLM is configured (`--offline-llm`).

The extractive "LLM" answers by quoting the first sentence of the top sources (with their citation tags);
it produces plumbing-level output only. Runs using it are labelled ``llm_mode = offline`` and must not be
reported as LLM quality results.
"""

from __future__ import annotations

import re

from langchain_core.messages import AIMessage


class OfflineExtractiveLLM:
    """Deterministic stand-in for the chat model (HyDE passage, rerank order, extractive synthesis)."""

    def invoke(self, messages):  # noqa: ANN001
        system, human = messages[0].content, messages[-1].content
        if "HYPOTHETICAL" in system:
            q = re.search(r"Question: (.*)", human).group(1)
            angle = re.search(r"Angle: ([^-\n]+)", human).group(1).strip()
            return AIMessage(content=f"{q} ({angle}). The circular, section and clause set out the rule, the filing "
                                     f"procedure and the penalty or indemnity exposure.")
        if "rank passages" in system:
            return AIMessage(content="[1,2,3,4,5]")
        blocks = re.findall(r"(?ms)^(\[[^\]\n]+ · [^\]\n]+\])\n(.*?)(?=\n\n\[|\n\nQuestion:)", human)
        lines = []
        for tag, body in blocks[:4]:
            body = re.sub(r"\s+", " ", body)
            lines.append(f"- {re.split(r'(?<=[.])\s', body)[0][:240]} {tag}")
        return AIMessage(content="**Offline extractive stand-in (not an LLM answer)**\n" + "\n".join(lines))
