"""End-to-end check against a RUNNING backend (driven by scripts/e2e.sh).

1. health  2. ingest the whole sample corpus (data/raw/SAMPLE_*)  3. one gold question per practice area on every
engine  4. a 6-question benchmark  5. assert the 4 KPIs are populated *with measured values*.

Stdlib only. Usage: python scripts/e2e_check.py http://127.0.0.1:8765 [--allow-offline]
"""

from __future__ import annotations

import json
import mimetypes
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENGINES = ("standard", "hyde", "graph")
AREAS = ("tax", "grc", "deal")
BUCKETS = ("retrieval_ms", "graph_traversal_ms", "llm_ms")
FAILURES: list[str] = []


def check(ok: bool, what: str) -> None:
    print(("  ok   " if ok else "  FAIL ") + what, flush=True)
    if not ok:
        FAILURES.append(what)


def call(base: str, method: str, path: str, body: dict | None = None, *, timeout: float = 600) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base + path, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise SystemExit(f"{method} {path} -> HTTP {e.code}: {e.read()[:400]!r}") from e


def upload(base: str, files: list[Path]) -> dict:
    boundary = uuid.uuid4().hex
    parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="practice_area"\r\n\r\nauto\r\n'.encode()]
    for f in files:
        ctype = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="files"; filename="{f.name}"\r\n'
                     f"Content-Type: {ctype}\r\n\r\n".encode() + f.read_bytes() + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    req = urllib.request.Request(base + "/api/ingest", data=b"".join(parts), method="POST",
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def poll(base: str, path: str, timeout: float) -> dict:
    end = time.time() + timeout
    while time.time() < end:
        s = call(base, "GET", path)
        if s["status"] in ("done", "error"):
            return s
        time.sleep(1)
    raise SystemExit(f"timed out waiting for {path}")


def positive(x: object) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x >= 0


def main() -> int:
    base = sys.argv[1].rstrip("/")
    allow_offline = "--allow-offline" in sys.argv
    print("== health")
    h = call(base, "GET", "/api/health")
    check(h.get("status") in ("ok", "healthy") or bool(h), f"health: {json.dumps(h)[:120]}")

    print("== ingest sample corpus")
    files = sorted((ROOT / "data" / "raw").glob("SAMPLE_*"))
    check(len(files) >= 12, f"{len(files)} sample files found")
    job = upload(base, files)
    s = poll(base, f"/api/ingest/jobs/{job['job_id']}", 900)
    check(s["status"] == "done", f"ingest job finished: {s['status']} {s.get('error') or ''}")
    docs = call(base, "GET", "/api/documents")
    check(len(docs["documents"]) == len(files), f"{len(docs['documents'])} documents indexed")
    check({d["practice_area"] for d in docs["documents"]} >= set(AREAS), "all three practice areas present")
    check(docs["total_chunks"] > 0, f"{docs['total_chunks']} chunks")

    print("== one question per practice area on each engine")
    gold = json.loads((ROOT / "data" / "eval" / "gold.json").read_text())["questions"]
    for area in AREAS:
        q = next(g for g in gold if g["practice_area"] == area)
        for engine in ENGINES:
            r = call(base, "POST", "/api/chat", {"query": q["question"], "practice_area": area, "engine": engine})
            res = r["results"][0]
            check(bool(res["answer"].strip()) and not res["errors"] and positive(res["timings"].get("total_ms"))
                  and len(res["citations"]) > 0,
                  f"{area}/{engine}: answered with {len(res['citations'])} citation(s), {res['timings'].get('total_ms', 0):.0f} ms")

    print("== 6-question benchmark")
    run = call(base, "POST", "/api/benchmark/run", {"limit": 6, "warmup": 0, "run_id": f"e2e-{int(time.time())}"})
    st = poll(base, f"/api/benchmark/runs/{run['run_id']}", 3600)
    check(st["status"] == "done", f"benchmark finished: {st['status']} {st.get('error') or ''}")
    if st["status"] != "done":
        return report()
    res = call(base, "GET", f"/api/benchmark/results/{run['run_id']}")
    overall = res["aggregates"]["overall"]
    check(set(overall) == set(ENGINES), f"results for {sorted(overall)}")
    check(res["config"]["n_questions"] == 6, "6 questions")
    if res["config"]["llm_mode"] == "offline":
        check(allow_offline, "LLM mode is OFFLINE (faithfulness = lexical proxy; use E2E_REAL_LLM=1 for real judging)")

    print("== 4 KPIs populated (measured values only)")
    for e in ENGINES:
        a = overall[e]
        check(a["n_failed"] == 0, f"{e}: no failed questions")
        check((a["recall"] or {}).get("n", 0) > 0 and 0 <= a["recall"]["mean"] <= 1, f"{e}: 1 retrieval context recall = {a['recall']}")
        check((a["faithfulness"] or {}).get("n", 0) > 0 and 0 <= a["faithfulness"]["mean"] <= 1, f"{e}: 2 faithfulness = {a['faithfulness']}")
        lat = a["latency"]
        check(lat["total"]["n"] == 6 and lat["total"]["mean"] > 0
              and all(positive(lat["buckets"][b]["mean"]) for b in BUCKETS), f"{e}: 4 latency total + retrieval/graph/LLM split")
    g = overall["graph"]
    check((g["er_link_f1"] or {}).get("n", 0) > 0, f"graph: 3 entity-relation resolution = {g['er_link_f1']}")
    check(positive(res["graph_build_er"].get("entity_resolution_accuracy")), "graph build entity-resolution accuracy present")
    check(overall["graph"]["latency"]["buckets"]["graph_traversal_ms"]["mean"] > 0, "graph engine measured graph traversal time")
    k = call(base, "GET", "/api/kpis")
    check(all(k["engines"][e]["benchmark"] and k["engines"][e]["latency"] for e in ENGINES), "/api/kpis serves the same measurements")
    return report()


def report() -> int:
    print(f"\n{'E2E FAILED' if FAILURES else 'E2E PASSED'}" + (f": {len(FAILURES)} failed check(s)" if FAILURES else ""))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
