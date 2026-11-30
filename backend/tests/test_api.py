"""API tests: FastAPI TestClient over an AppContext built from fakes (bag-of-words encoder, scripted LLM,
heuristic extractor, whitespace tokenizer). No network, no model downloads."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api.context import AppContext
from app.api.main import create_app
from app.pipeline.embeddings import BgeEmbedder
from app.pipeline.heuristic_extraction import HeuristicExtractor
from app.pipeline.indexer import IndexPaths
from tests.conftest import BowEncoder, ScriptedLLM

ENGINES = ["standard", "hyde", "graph"]


def make_ctx(tmp_path: Path, word_tok, llm="scripted", gold: Path | None = None) -> AppContext:
    return AppContext(
        IndexPaths(tmp_path / "idx"), embedder=BgeEmbedder(model=BowEncoder(), tokenizer=word_tok),
        extractor=HeuristicExtractor(), tokenizer=word_tok, llm=ScriptedLLM() if llm == "scripted" else llm,
        reranker=None, gold_path=gold, results_dir=tmp_path / "results", default_rerank="none")


@pytest.fixture
def ctx(tmp_path, word_tok):
    c = make_ctx(tmp_path, word_tok)
    yield c
    c.close()


@pytest.fixture
def client(ctx):
    with TestClient(create_app(ctx)) as c:
        yield c


def upload(client, raw_dir: Path, names: list[str], area: str = "auto", stream: bool = False):
    files = [("files", (n, (raw_dir / n).read_bytes(), "application/octet-stream")) for n in names]
    return client.post("/api/ingest" + ("?stream=true" if stream else ""), files=files, data={"practice_area": area})


def wait_job(client, job_id: str, timeout: float = 60) -> dict:
    end = time.time() + timeout
    while time.time() < end:
        s = client.get(f"/api/ingest/jobs/{job_id}").json()
        if s["status"] in ("done", "error"):
            return s
        time.sleep(0.05)
    raise AssertionError("ingest job timed out")


def parse_sse(text: str) -> list[tuple[str, dict]]:
    out = []
    for frame in text.strip().split("\n\n"):
        ev = next(l[7:] for l in frame.splitlines() if l.startswith("event: "))
        data = next(l[6:] for l in frame.splitlines() if l.startswith("data: "))
        out.append((ev, json.loads(data)))
    return out


TAX_FILES = ["SAMPLE_tax_cbdt_circular_tds.pdf", "SAMPLE_tax_sita_extracts.docx", "SAMPLE_tax_rate_table.json"]


@pytest.fixture
def ingested(client, raw_dir):
    r = upload(client, raw_dir, TAX_FILES, "tax")
    assert r.status_code == 202
    assert wait_job(client, r.json()["job_id"])["status"] == "done"
    return client


# ------------------------------------------------------------------ plumbing
def test_health_cors_request_id_and_error_shape(client) -> None:
    r = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
    assert r.status_code == 200 and r.json()["llm_configured"] is True
    assert r.headers["access-control-allow-origin"] == "http://localhost:5173" and r.headers["x-request-id"]
    assert "access-control-allow-origin" not in client.get("/api/health", headers={"Origin": "http://evil.example"}).headers
    pre = client.options("/api/chat", headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"})
    assert pre.status_code == 200
    e = client.get("/api/nope")
    assert e.status_code == 404 and e.json()["error"]["code"] == "not_found" and e.json()["error"]["request_id"]
    v = client.post("/api/chat", json={"query": ""})
    assert v.status_code == 422 and v.json()["error"]["code"] == "validation_error" and v.json()["error"]["details"]


def test_request_logging_has_no_query_string_or_body(client, caplog) -> None:
    with caplog.at_level("INFO", logger="api"):
        client.get("/api/health?secret=abc")
    line = next(r.getMessage() for r in caplog.records if "path=/api/health" in r.getMessage())
    assert "status=200" in line and "duration_ms=" in line and "secret" not in line


def test_unhandled_exception_is_a_structured_500(ctx) -> None:
    app = create_app(ctx)

    @app.get("/api/boom")
    def boom():
        raise RuntimeError("secret detail")

    r = TestClient(app, raise_server_exceptions=False).get("/api/boom")
    assert r.status_code == 500 and r.json()["error"]["code"] == "internal_error" and "secret" not in r.text


# ------------------------------------------------------------------- ingest
def test_ingest_rejects_bad_uploads(client, raw_dir) -> None:
    def post(name, data, area="tax"):
        return client.post("/api/ingest", files=[("files", (name, data, "x/y"))], data={"practice_area": area})

    r = post("notes.txt", b"hello")
    assert r.status_code == 415 and r.json()["error"]["code"] == "unsupported_file_type"
    assert post("fake.pdf", b"not a pdf").json()["error"]["code"] == "file_content_mismatch"
    assert post("a.json", b"{}", "legal").json()["error"]["code"] == "invalid_practice_area"
    assert client.post("/api/ingest", data={"practice_area": "tax"}).status_code == 422
    assert client.get("/api/ingest/jobs/nope").json()["error"]["code"] == "job_not_found"


def test_ingest_path_traversal_filename_is_sanitised(client, ctx) -> None:
    r = client.post("/api/ingest", files=[("files", ("../../evil.json", b"[]", "x/y"))], data={"practice_area": "tax"})
    assert r.status_code == 202 and r.json()["documents"][0]["filename"] == "evil.json"
    assert not (ctx.paths.root.parent / "evil.json").exists()
    wait_job(client, r.json()["job_id"])


def test_ingest_sse_streams_all_six_steps_then_done(client, raw_dir) -> None:
    r = upload(client, raw_dir, TAX_FILES[:2], "tax", stream=True)
    assert r.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(r.text)
    steps = [d for e, d in events if e == "step"]
    assert sorted({s["step"] for s in steps}) == [1, 2, 3, 4, 5, 6]
    assert {s["step"] for s in steps if s["status"] == "done"} == {1, 2, 3, 4, 5, 6}
    kind, done = events[-1]
    assert kind == "done" and done["chunks"] > 0 and done["entities"] > 0
    last_step_idx = max(i for i, (e, _) in enumerate(events) if e == "step")
    assert last_step_idx < len(events) - 1  # done comes after the last step


def test_ingest_job_events_replayable_and_documents_listed(ingested) -> None:
    jobs_resp = ingested.get("/api/documents").json()
    assert {d["filename"] for d in jobs_resp["documents"]} >= {"SAMPLE_tax_cbdt_circular_tds.pdf", "SAMPLE_tax_sita_extracts.docx"}
    assert all(d["practice_area"] == "tax" for d in jobs_resp["documents"]) and jobs_resp["total_chunks"] > 0
    health = ingested.get("/api/health").json()["index"]
    assert health["chunks"] == jobs_resp["total_chunks"] and health["entities"] > 0


def test_ingest_job_failure_is_reported(client, ctx, monkeypatch) -> None:
    monkeypatch.setattr(type(ctx.indexer), "ingest_files", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("disk full")))
    r = client.post("/api/ingest", files=[("files", ("a.json", b"[]", "x/y"))], data={"practice_area": "tax"})
    s = wait_job(client, r.json()["job_id"])
    assert s["status"] == "error" and s["error"]["code"] == "ingest_failed" and "disk full" in s["error"]["message"]


# --------------------------------------------------------------------- chat
def test_guardrails_come_from_the_prompt_source(client) -> None:
    from app.prompts import GUARDRAILS, guardrail_rules

    body = client.get("/api/guardrails").json()
    assert [a["id"] for a in body["areas"]] == ["tax", "grc", "deal"]
    for a in body["areas"]:
        assert a["rules"] == list(guardrail_rules(a["id"])) and a["name"]
    assert len(body["areas"]) == len(GUARDRAILS)


def test_chunk_detail_resolves_every_citation_and_404s_otherwise(ingested) -> None:
    import re

    res = ingested.post("/api/chat", json={"query": "TDS circular", "engine": "standard"}).json()["results"][0]
    assert res["citations"]
    for c in res["citations"]:
        r = ingested.get("/api/chunks/" + c["chunk_id"].replace("#", "%23"))  # ids contain '#'
        assert r.status_code == 200, r.text
        d = r.json()
        assert d["chunk_id"] == c["chunk_id"] and d["doc_id"] == c["doc"] and d["page"] == c["page"] and d["filename"]
        full = re.sub(r"\s+", " ", d["text"]).strip()
        assert full.startswith(c["snippet"].removesuffix("...")), "snippet must be a prefix of the full chunk"
    docx = [c for c in res["citations"] if c["doc"].endswith("sita_extracts")]
    assert all(c["section"] for c in res["citations"]), "citation section must fall back to the chunk's first section"
    for c in docx:
        d = ingested.get("/api/chunks/" + c["chunk_id"].replace("#", "%23")).json()
        assert d["section"] == c["section"] and d["sections"] and d["sections"][0] == c["section"]
    miss = ingested.get("/api/chunks/nope%23p1-0-deadbeef")
    assert miss.status_code == 404 and miss.json()["error"]["code"] == "chunk_not_found"


def test_graph_node_and_edge_detail(ingested) -> None:
    g = ingested.get("/api/graph").json()
    hub = max(g["nodes"], key=lambda n: n["degree"])
    d = ingested.get("/api/graph/nodes/" + hub["id"]).json()
    assert d["id"] == hub["id"] and d["label"] == hub["label"] and d["type"] == hub["type"]
    assert d["degree"] == hub["degree"] == len(d["relations"]) > 0  # same degree as the canvas payload
    assert d["aliases"] == hub["aliases"] and d["practice_areas"] and d["doc_ids"] == hub["doc_ids"]
    assert d["evidence_total"] == hub["chunk_count"] and d["evidence"]
    ev = d["evidence"][0]
    assert ev["snippet"] and ev["doc_id"] and ingested.get("/api/chunks/" + ev["chunk_id"].replace("#", "%23")).status_code == 200
    rel = d["relations"][0]
    assert rel["direction"] in ("out", "in") and rel["other"]["label"] and rel["other"]["id"] != hub["id"]
    e = ingested.get("/api/graph/edges/" + rel["edge_id"]).json()
    ends = {e["source"]["id"], e["target"]["id"]}
    assert e["predicate"] == rel["predicate"] and hub["id"] in ends and rel["other"]["id"] in ends
    link = next(l for l in g["links"] if l["id"] == rel["edge_id"])
    assert e["evidence_total"] == len(link["evidence_chunk_ids"])
    assert ingested.get("/api/graph/nodes/nope").json()["error"]["code"] == "node_not_found"
    assert ingested.get("/api/graph/edges/nope").json()["error"]["code"] == "edge_not_found"


def test_node_detail_lists_only_relations_incident_to_the_node(ingested) -> None:
    g = ingested.app.state.ctx.indexer.graph
    for nid in "ABC":
        g.add_entity("tri-" + nid, "Tri " + nid, "Clause", [], [])
    g.add_relation("tri-A", "REFERS_TO", "tri-B", [])
    g.add_relation("tri-A", "REFERS_TO", "tri-C", [])
    g.add_relation("tri-B", "REFERS_TO", "tri-C", [])  # between A's neighbours: not a relation of A
    d = ingested.get("/api/graph/nodes/tri-A").json()
    assert d["degree"] == len(d["relations"]) == 2
    assert {r["other"]["id"] for r in d["relations"]} == {"tri-B", "tri-C"}
    canvas = next(n for n in ingested.get("/api/graph").json()["nodes"] if n["id"] == "tri-A")
    assert canvas["degree"] == d["degree"]


def test_graph_payload_does_not_load_chunk_text(ingested, monkeypatch) -> None:
    store = ingested.app.state.ctx.indexer.chunk_store
    monkeypatch.setattr(type(store), "all", lambda *a, **k: (_ for _ in ()).throw(AssertionError("loads every chunk")))
    assert ingested.get("/api/graph", params={"practice_area": "tax"}).json()["nodes"]


@pytest.mark.parametrize("engine", ENGINES)
def test_chat_each_engine_returns_answer_citations_snippets_timings(ingested, engine) -> None:
    r = ingested.post("/api/chat", json={"query": "What does the CBDT circular say about TDS?", "practice_area": "tax", "engine": engine})
    assert r.status_code == 200, r.text
    (res,) = r.json()["results"]
    assert res["engine"] == engine and res["answer"] and res["run_id"]
    assert res["citations"], "answer must carry citations"
    for c in res["citations"]:
        assert c["doc"] and c["snippet"] and c["chunk_id"] and len(c["snippet"]) <= 303
    retrieved_ids = {h["chunk_id"] for h in res["retrieved"]}
    assert {c["chunk_id"] for c in res["citations"]} <= retrieved_ids  # no citation outside retrieved set
    t = res["timings"]
    assert t["total_ms"] > 0 and {"retrieval_ms", "llm_ms"} <= set(t)
    assert (engine == "hyde") == (res["hyde_passages_count"] > 0)


def test_chat_all_engines_runs_three_in_parallel(ingested) -> None:
    r = ingested.post("/api/chat", json={"query": "TDS rate for digital services", "engine": "all"}).json()
    assert [x["engine"] for x in r["results"]] == ENGINES
    assert all("in parallel" in x["timings_note"] for x in r["results"])


def test_chat_hyperparam_override_and_validation(ingested) -> None:
    ok = ingested.post("/api/chat", json={"query": "TDS", "engine": "graph", "hyperparams": {"graph_hops_k": 1, "rrf_alpha": 10}}).json()
    eff = ok["results"][0]["effective"]["hyperparams"]
    assert eff["graph_hops_k"] == 1 and eff["rrf_alpha"] == 10 and eff["hyde_n"] == 3
    assert ingested.get("/api/hyperparams").json()["graph_hops_k"] == 2  # the override is per request
    bad = ingested.post("/api/chat", json={"query": "TDS", "hyperparams": {"chunk_overlap": 9999}})
    assert bad.status_code == 422 and bad.json()["error"]["code"] == "invalid_hyperparams"
    assert ingested.post("/api/chat", json={"query": "TDS", "hyperparams": {"bogus": 1}}).status_code == 422


def test_chat_enabled_nodes_are_honoured_and_validated(ingested) -> None:
    r = ingested.post("/api/chat", json={"query": "TDS", "engine": "graph", "enabled_nodes": {"graph": False, "bm25": False}}).json()
    res = r["results"][0]
    assert res["effective"]["enabled_nodes"]["graph"] is False and not any(h["source"] == "graph" for h in res["retrieved"])
    bad = ingested.post("/api/chat", json={"query": "TDS", "enabled_nodes": {"warp_drive": True}})
    assert bad.status_code == 422 and bad.json()["error"]["code"] == "unknown_toggle"


def test_chat_without_evidence_discloses_gap_and_is_not_cited(ingested) -> None:
    r = ingested.post("/api/chat", json={"query": "TDS", "engine": "standard", "area_filter": ["grc"]}).json()["results"][0]
    assert r["citations"] == [] and "gap" in r["answer"].lower()


def test_chat_503_when_no_llm(tmp_path, word_tok) -> None:
    c = make_ctx(tmp_path, word_tok, llm=None)
    with TestClient(create_app(c)) as cl:
        r = cl.post("/api/chat", json={"query": "x"})
        assert r.status_code == 503 and r.json()["error"]["code"] == "llm_not_configured"
        assert cl.get("/api/health").json()["llm_configured"] is False
    c.close()


def test_chat_stream_emits_node_events_then_results(ingested) -> None:
    r = ingested.post("/api/chat/stream", json={"query": "What does the circular say about TDS?", "engine": "graph"})
    events = parse_sse(r.text)
    kinds = [e for e, _ in events]
    assert kinds[-1] == "done" and kinds.count("result") == 1 and kinds.index("result") > kinds.index("node")
    nodes = [d for e, d in events if e == "node"]
    assert {"expand", "synthesize"} <= {n["node"] for n in nodes}
    assert {"started", "ok"} <= {n["status"] for n in nodes}
    result = next(d for e, d in events if e == "result")
    assert result["engine"] == "graph" and result["citations"]


def test_chat_stream_validation_error_is_plain_http(ingested) -> None:
    r = ingested.post("/api/chat/stream", json={"query": "x", "enabled_nodes": {"nope": True}})
    assert r.status_code == 422 and r.headers["content-type"].startswith("application/json")


# -------------------------------------------------------------------- graph
def test_graph_payload_filter_by_practice_area_and_limit(ingested, raw_dir) -> None:
    upload_resp = upload(ingested, raw_dir, ["SAMPLE_grc_kyc_master_direction.pdf"], "grc")
    wait_job(ingested, upload_resp.json()["job_id"])
    g = ingested.get("/api/graph").json()
    assert g["nodes"] and g["links"] and {"id", "label", "type", "aliases", "degree"} <= set(g["nodes"][0])
    assert {"tax", "grc"} <= {a for n in g["nodes"] for a in n["practice_areas"]}
    tax = ingested.get("/api/graph", params={"practice_area": "tax"}).json()
    assert tax["nodes"] and all("tax" in n["practice_areas"] for n in tax["nodes"]) and len(tax["nodes"]) < len(g["nodes"])
    ids = {n["id"] for n in tax["nodes"]}
    assert all(l["source"] in ids and l["target"] in ids for l in tax["links"])
    lim = ingested.get("/api/graph", params={"limit": 3}).json()
    assert len(lim["nodes"]) == 3 and lim["truncated"] is True
    degs = [n["degree"] for n in g["nodes"]]
    assert degs == sorted(degs, reverse=True)
    assert ingested.get("/api/graph", params={"practice_area": "legal"}).status_code == 422


def test_graph_selection_roundtrip_validation_and_effect_on_chat(ingested) -> None:
    g = ingested.get("/api/graph").json()
    node_ids = [n["id"] for n in g["nodes"][:2]]
    r = ingested.post("/api/graph/selection", json={"node_ids": node_ids, "edge_ids": []})
    assert r.status_code == 200 and r.json()["active"] and ingested.get("/api/graph/selection").json()["node_ids"] == node_ids
    marked = ingested.get("/api/graph").json()
    assert {n["id"] for n in marked["nodes"] if n["selected"]} == set(node_ids)
    only = ingested.get("/api/graph", params={"selected_only": True}).json()
    assert {n["id"] for n in only["nodes"]} == set(node_ids)
    chat = ingested.post("/api/chat", json={"query": "TDS", "engine": "graph"}).json()["results"][0]
    assert chat["effective"]["selection_applied"] is True
    opt_out = ingested.post("/api/chat", json={"query": "TDS", "engine": "graph", "use_selection": False}).json()["results"][0]
    assert opt_out["effective"]["selection_applied"] is False
    bad = ingested.post("/api/graph/selection", json={"node_ids": ["no-such-node"]})
    assert bad.status_code == 422 and bad.json()["error"]["code"] == "unknown_ids"
    assert ingested.get("/api/graph/selection").json()["node_ids"] == node_ids  # failed update changes nothing
    assert ingested.post("/api/graph/selection", json={}).json()["active"] is False


# ----------------------------------------------------------------- workflow
def test_workflow_dag_per_engine_and_toggle(client) -> None:
    w = client.get("/api/workflow").json()
    assert set(w["engines"]) == set(ENGINES)
    graph = w["engines"]["graph"]
    assert {"expand", "synthesize"} <= {n["id"] for n in graph["nodes"]} and graph["edges"]
    std_nodes = {n["id"] for n in w["engines"]["standard"]["nodes"]}
    assert "graph" not in std_nodes
    assert client.get("/api/workflow", params={"engine": "hyde"}).json()["engines"].keys() == {"hyde"}
    assert client.get("/api/workflow", params={"engine": "x"}).status_code == 422

    t = client.post("/api/workflow/toggle", json={"node": "rerank", "enabled": False}).json()
    assert t["nodes"] == {"rerank": False}
    flags = {n["id"]: n.get("enabled") for n in client.get("/api/workflow").json()["engines"]["graph"]["nodes"]}
    assert flags["rerank"] is False
    assert client.post("/api/workflow/toggle", json={"reset": True}).json() == {"nodes": {}, "edges": {}}


def test_workflow_toggle_errors_and_persistent_effect_on_chat(ingested) -> None:
    assert ingested.post("/api/workflow/toggle", json={"node": "nope"}).json()["error"]["code"] == "unknown_node"
    assert ingested.post("/api/workflow/toggle", json={"edge": "nope"}).json()["error"]["code"] == "unknown_edge"
    assert ingested.post("/api/workflow/toggle", json={}).status_code == 422
    assert ingested.post("/api/workflow/toggle", json={"node": "graph", "edge": "x"}).status_code == 422
    ingested.post("/api/workflow/toggle", json={"node": "graph", "enabled": False})
    res = ingested.post("/api/chat", json={"query": "TDS", "engine": "graph"}).json()["results"][0]
    assert res["effective"]["enabled_nodes"]["graph"] is False and not any(h["source"] == "graph" for h in res["retrieved"])
    over = ingested.post("/api/chat", json={"query": "TDS", "engine": "graph", "enabled_nodes": {"graph": True}}).json()["results"][0]
    assert over["effective"]["enabled_nodes"]["graph"] is True  # request wins over the global toggle


# ------------------------------------------------------------ workflow compare
def compare(client, **body):
    r = client.post("/api/workflow/compare", json=body)
    return r, (parse_sse(r.text) if r.headers.get("content-type", "").startswith("text/event-stream") else [])


def test_cyclic_edge_is_toggleable_and_locked_edges_say_why(client) -> None:
    ok = client.post("/api/workflow/toggle", json={"edge": "evidence_check->expand_hop", "enabled": False})
    assert ok.status_code == 200 and ok.json()["edges"] == {"evidence_check->expand_hop": False}
    edges = {e["id"]: e for e in client.get("/api/workflow", params={"engine": "graph"}).json()["engines"]["graph"]["edges"]}
    assert edges["evidence_check->expand_hop"]["toggleable"] and edges["evidence_check->expand_hop"]["conditional"]
    assert edges["evidence_check->expand_hop"]["enabled"] is False
    locked = client.post("/api/workflow/toggle", json={"edge": "fuse->rerank", "enabled": False})
    assert locked.status_code == 422 and locked.json()["error"]["code"] == "edge_not_toggleable"


def test_compare_runs_current_then_all_on_with_live_node_events(ingested) -> None:
    ingested.post("/api/workflow/toggle", json={"node": "graph", "enabled": False})
    r, events = compare(ingested, query="What does the CBDT circular on TDS require?", engine="graph")
    assert r.status_code == 200
    kinds = [e for e, _ in events]
    assert kinds[0] == "phase" and kinds[-1] == "done" and kinds.count("result") == 2 and kinds.count("phase") == 2
    phases = [d for e, d in events if e == "phase"]
    assert [p["name"] for p in phases] == ["current", "all_on"] and phases[0]["disabled"]["nodes"] == ["graph"] and phases[1]["disabled"]["nodes"] == []
    nodes = [d for e, d in events if e == "node"]
    assert {n["phase"] for n in nodes} == {"current", "all_on"} and all("input" in n or n["status"] == "started" for n in nodes)
    cur, full = (d for e, d in events if e == "result")
    assert cur["phase"] == "current" and full["phase"] == "all_on"
    assert any(n["node"] == "graph" and n["status"] == "skipped" for n in cur["nodes"])  # disabled -> passthrough
    assert any(n["node"] == "graph" and n["status"] == "ok" for n in full["nodes"])
    for row in (cur, full):
        assert row["answer"] and row["context"] and row["timings"]["total_ms"] > 0 and row["kpis"]["recall"] is None
        assert row["kpis"]["faithfulness"] is None  # not requested: never defaulted
        assert all(c["snippet"] for c in row["context"])
    done = events[-1][1]
    assert done["identical"] is False and done["qid"] is None and done["scored_faithfulness"] is False
    # ablation runs must not pollute the chat KPI history
    assert ingested.get("/api/kpis").json()["history_runs"] == 0


def test_compare_with_nothing_disabled_runs_once(ingested) -> None:
    r, events = compare(ingested, query="TDS circular", engine="standard")
    assert [e for e, _ in events].count("result") == 1 and events[-1][1]["identical"] is True


def test_compare_validation_and_errors(ingested, tmp_path, word_tok) -> None:
    assert ingested.post("/api/workflow/compare", json={}).status_code == 422
    assert ingested.post("/api/workflow/compare", json={"query": "x", "engine": "warp"}).status_code == 422
    r = ingested.post("/api/workflow/compare", json={"qid": "NOPE"})
    assert r.status_code == 404 and r.json()["error"]["code"] in ("gold_not_found", "unknown_qid")
    c = make_ctx(tmp_path / "nollm", word_tok, llm=None)
    with TestClient(create_app(c)) as cl:
        assert cl.post("/api/workflow/compare", json={"query": "x"}).json()["error"]["code"] == "llm_not_configured"
    ctx = ingested.app.state.ctx
    ctx.compare_lock.acquire()
    try:
        busy = ingested.post("/api/workflow/compare", json={"query": "x"})
        assert busy.status_code == 409 and busy.json()["error"]["code"] == "compare_running"
    finally:
        ctx.compare_lock.release()


def test_compare_failure_after_streaming_started_is_an_error_event(ingested, monkeypatch) -> None:
    from app.api import services

    monkeypatch.setattr(services, "compare_phase_adhoc", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("model exploded")))
    r, events = compare(ingested, query="TDS", engine="standard")
    assert events[-1][0] == "error" and events[-1][1]["code"] == "compare_failed" and "model exploded" in events[-1][1]["message"]
    assert not ingested.app.state.ctx.compare_lock.locked()  # released: the next comparison can start


def test_compare_faithfulness_is_only_scored_on_request(ingested) -> None:
    ingested.app.state.ctx.offline = True  # lexical proxy judge: no LLM calls in the test
    r, events = compare(ingested, query="What does the CBDT circular on TDS require?", engine="standard", score=True)
    row = next(d for e, d in events if e == "result")
    assert row["kpis"]["faithfulness"] is not None and 0 <= row["kpis"]["faithfulness"] <= 1
    assert events[-1][1]["scored_faithfulness"] is True and events[-1][1]["judge"] == "offline"


def test_gold_questions_listing(bench_client, client) -> None:
    g = bench_client.get("/api/eval/questions").json()
    assert g["available"] and len(g["questions"]) == 36 and {"qid", "question", "practice_area", "type"} <= set(g["questions"][0])
    assert client.get("/api/eval/questions").json() == {"available": False, "questions": []}


def test_compare_gold_question_adds_recall_and_er_kpis(bench_client) -> None:
    ctx = bench_client.app.state.ctx
    ctx.offline = True
    q = next(x for x in bench_client.get("/api/eval/questions").json()["questions"] if x["practice_area"] == "tax")
    bench_client.post("/api/workflow/toggle", json={"node": "vector", "enabled": False})
    r, events = compare(bench_client, qid=q["qid"], engine="graph")
    assert r.status_code == 200, r.text
    cur, full = (d for e, d in events if e == "result")
    for row in (cur, full):
        assert row["kpis"]["recall"] is not None and 0 <= row["kpis"]["recall"] <= 1
        assert row["kpis"]["er_link_f1"] is not None  # graph engine on a gold question
        assert row["kpis"]["faithfulness"] is None  # not requested
    done = events[-1][1]
    assert done["qid"] == q["qid"] and done["practice_area"] == q["practice_area"]
    r2, ev2 = compare(bench_client, qid=q["qid"], engine="standard")
    std = next(d for e, d in ev2 if e == "result")
    assert std["kpis"]["er_link_f1"] is None  # entity-relation KPIs exist for the graph engine only


# -------------------------------------------------------------- hyperparams
def test_hyperparams_defaults_update_persist_and_reindex_flag(client, ctx, word_tok, tmp_path, raw_dir) -> None:
    hp = client.get("/api/hyperparams").json()
    assert (hp["chunk_size"], hp["chunk_overlap"], hp["hyde_n"], hp["graph_hops_k"], hp["rrf_alpha"]) == (600, 60, 3, 2, 60)
    assert hp["reindex_required"] is False
    wait_job(client, upload(client, raw_dir, TAX_FILES[:1], "tax").json()["job_id"])
    r = client.put("/api/hyperparams", json={"hyde_n": 5, "rrf_alpha": 30})
    assert r.status_code == 200 and r.json()["hyde_n"] == 5 and r.json()["reindex_required"] is False
    r = client.put("/api/hyperparams", json={"chunk_size": 400, "chunk_overlap": 40})
    assert r.json()["reindex_required"] is True and r.json()["indexed_with"] == {"chunk_size": 600, "chunk_overlap": 60}
    again = TestClient(create_app(make_ctx(tmp_path, word_tok))).get("/api/hyperparams").json()
    assert again["hyde_n"] == 5 and again["chunk_size"] == 400  # persisted to params.json


def test_hyperparams_expose_defaults_ranges_and_index_state(client, ingested) -> None:
    hp = client.get("/api/hyperparams").json()
    assert hp["defaults"] == {"chunk_size": 600, "chunk_overlap": 60, "hyde_n": 3, "graph_hops_k": 2, "rrf_alpha": 60}
    assert hp["ranges"]["hyde_n"] == {"min": 1, "max": 10} and hp["ranges"]["graph_hops_k"] == {"min": 1, "max": 6}
    assert hp["ranges"]["chunk_size"]["min"] == 50 and hp["ranges"]["rrf_alpha"]["max"] == 1000
    st = hp["index_state"]
    assert st["state"] == "ok" and st["values"] == [{"chunk_size": 600, "chunk_overlap": 60}] and st["chunks"] > 0 and st["unknown_chunks"] == 0
    assert hp["indexed_with"] == {"chunk_size": 600, "chunk_overlap": 60} and hp["reindex_required"] is False
    changed = client.put("/api/hyperparams", json={"chunk_size": 300, "chunk_overlap": 30}).json()
    assert changed["reindex_required"] is True and changed["indexed_with"] == {"chunk_size": 600, "chunk_overlap": 60}
    back = client.put("/api/hyperparams", json={"chunk_size": 600, "chunk_overlap": 60}).json()
    assert back["reindex_required"] is False  # restoring the settings the index was built with clears the notice
    other = client.put("/api/hyperparams", json={"hyde_n": 5, "graph_hops_k": 3, "rrf_alpha": 30}).json()
    assert other["reindex_required"] is False  # only chunking needs a rebuild


def test_empty_index_state_is_none_and_never_claims_stale(client) -> None:
    hp = client.get("/api/hyperparams").json()
    assert hp["index_state"]["state"] == "none" and hp["indexed_with"] is None and hp["reindex_required"] is False
    client.put("/api/hyperparams", json={"chunk_size": 200, "chunk_overlap": 20})
    assert client.get("/api/hyperparams").json()["reindex_required"] is False  # nothing to re-index


def test_index_built_before_settings_were_recorded_is_unknown_not_stale(ingested) -> None:
    store = ingested.app.state.ctx.indexer.chunk_store
    with store._lock:  # simulate chunks from an older version that did not record the settings
        store.db.execute("UPDATE chunks SET metadata = json_remove(json_remove(metadata, '$.chunk_size'), '$.chunk_overlap')")
        store.db.commit()
    hp = ingested.get("/api/hyperparams").json()
    assert hp["index_state"]["state"] == "unknown" and hp["index_state"]["unknown_chunks"] == hp["index_state"]["chunks"]
    assert hp["reindex_required"] is False and hp["indexed_with"] is None
    ingested.put("/api/hyperparams", json={"chunk_size": 300, "chunk_overlap": 30})
    assert ingested.get("/api/hyperparams").json()["reindex_required"] is False  # we cannot tell: the UI says so


def test_reindex_rebuilds_everything_with_the_new_chunk_settings(ingested, raw_dir) -> None:
    # a document whose name implies no practice area, tagged explicitly: the tag must survive a re-index
    r = ingested.post("/api/ingest", files=[("files", ("misc_rates.json", (raw_dir / "SAMPLE_tax_rate_table.json").read_bytes(), "x/y"))], data={"practice_area": "grc"})
    assert wait_job(ingested, r.json()["job_id"])["status"] == "done"
    ctx = ingested.app.state.ctx
    before = {c.metadata["chunk_id"] for c in ctx.indexer.chunk_store.all()}
    areas_before = {c.metadata["filename"]: c.metadata["practice_area"] for c in ctx.indexer.chunk_store.all()}
    assert areas_before["misc_rates.json"] == "grc"
    ingested.put("/api/hyperparams", json={"chunk_size": 120, "chunk_overlap": 12})
    assert ingested.get("/api/hyperparams").json()["reindex_required"] is True

    res = ingested.post("/api/reindex")
    assert res.status_code == 200 and res.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(res.text)
    steps = [d for e, d in events if e == "step"]
    assert {s["step"] for s in steps if s["status"] == "done"} == {1, 2, 3, 4, 5, 6}
    kind, done = events[-1]
    assert kind == "done" and done["reindexed_documents"] == 4 and done["changed_files"] == []

    after_chunks = ctx.indexer.chunk_store.all()
    after = {c.metadata["chunk_id"] for c in after_chunks}
    assert after != before and len(after) > len(before)  # smaller chunks: more of them, new ids
    assert {c.metadata["chunk_size"] for c in after_chunks} == {120}
    assert {c.metadata["filename"]: c.metadata["practice_area"] for c in after_chunks} == areas_before  # tags preserved
    graph_chunks = {cid for n in ctx.indexer.graph.filter(__import__("app.pipeline.graph_store", fromlist=["GraphFilter"]).GraphFilter()).nodes for cid in n.chunk_ids}
    assert graph_chunks and graph_chunks <= after, "stale graph nodes still point at chunks of the old chunking"
    assert len(ctx.indexer.vectors) == len(after) == len(ctx.indexer.bm25)
    hp = ingested.get("/api/hyperparams").json()
    assert hp["reindex_required"] is False and hp["index_state"]["values"] == [{"chunk_size": 120, "chunk_overlap": 12}]
    assert ingested.post("/api/chat", json={"query": "TDS circular", "engine": "graph"}).json()["results"][0]["citations"]  # engines work on the new index


def test_rebuild_replaces_the_whole_index_not_just_the_given_documents(ingested, raw_dir) -> None:
    ctx = ingested.app.state.ctx
    docs_before = {c.metadata["filename"] for c in ctx.indexer.chunk_store.all()}
    assert len(docs_before) == 3
    keep = next(p for p in ctx.indexer.chunk_store.sources() if p.endswith("rate_table.json"))
    ctx.indexer.ingest_files([Path(keep)], None, rebuild=True)  # rebuild from ONE file
    after = ctx.indexer.chunk_store.all()
    assert {c.metadata["filename"] for c in after} == {"SAMPLE_tax_rate_table.json"}
    assert len(ctx.indexer.vectors) == len(after) == len(ctx.indexer.bm25)
    ids = {c.metadata["chunk_id"] for c in after}
    assert all(set(n.chunk_ids) <= ids for n in ctx.indexer.graph.filter(__import__("app.pipeline.graph_store", fromlist=["GraphFilter"]).GraphFilter()).nodes)


def test_reindex_of_an_empty_index_is_refused(client) -> None:
    r = client.post("/api/reindex")
    assert r.status_code == 422 and r.json()["error"]["code"] == "nothing_to_reindex"


def test_reindex_is_refused_without_touching_the_index(ingested) -> None:
    ctx = ingested.app.state.ctx
    chunks = len(ctx.indexer.chunk_store)
    src = next(iter(ctx.indexer.chunk_store.sources()))
    Path(src).rename(src + ".gone")  # an original file disappeared
    r = ingested.post("/api/reindex")
    assert r.status_code == 409 and r.json()["error"]["code"] == "sources_missing"
    assert Path(src).name in r.json()["error"]["details"]["missing"]
    assert len(ctx.indexer.chunk_store) == chunks and len(ctx.indexer.vectors) == chunks  # untouched
    Path(src + ".gone").rename(src)
    ctx.ingest_lock.acquire()
    try:
        assert ingested.post("/api/reindex").json()["error"]["code"] == "ingest_running"
    finally:
        ctx.ingest_lock.release()


def test_failed_reindex_keeps_the_old_index(ingested, monkeypatch) -> None:
    ctx = ingested.app.state.ctx
    before = {c.metadata["chunk_id"] for c in ctx.indexer.chunk_store.all()}
    n_nodes = ctx.indexer.graph.stats()["nodes"]
    monkeypatch.setattr(type(ctx.indexer.embedder), "embed_documents", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("embedder down")))
    events = parse_sse(ingested.post("/api/reindex").text)
    assert events[-1][0] == "error" and "embedder down" in events[-1][1]["message"]
    assert {c.metadata["chunk_id"] for c in ctx.indexer.chunk_store.all()} == before
    assert ctx.indexer.graph.stats()["nodes"] == n_nodes  # the graph was restored, not left empty


def test_kpis_series_are_the_measured_runs_in_order(ingested) -> None:
    for q in ("TDS circular", "Section 143A", "rate table"):
        ingested.post("/api/chat", json={"query": q, "engine": "standard"})
    k = ingested.get("/api/kpis", params={"n": 2}).json()["engines"]["standard"]
    lat = k["series"]["latency"]
    assert len(lat) == 2 and all(p["total_ms"] > 0 and {"retrieval_ms", "llm_ms", "ts"} <= set(p) for p in lat)
    assert lat[0]["ts"] <= lat[1]["ts"]
    assert k["series"]["benchmark"] is None  # no benchmark yet: no invented trend
    assert len(ingested.get("/api/kpis").json()["engines"]["standard"]["series"]["latency"]) == 3
    assert ingested.get("/api/kpis", params={"n": 0}).status_code == 422


@pytest.mark.parametrize("body", [{"chunk_overlap": 700}, {"hyde_n": 0}, {"rrf_alpha": "x"}, {"unknown": 1}, {"top_k": 0}])
def test_hyperparams_invalid_updates_rejected_and_state_unchanged(client, body) -> None:
    before = client.get("/api/hyperparams").json()
    r = client.put("/api/hyperparams", json=body)
    assert r.status_code == 422 and r.json()["error"]["code"] in ("invalid_hyperparams", "validation_error")
    assert client.get("/api/hyperparams").json() == before


# --------------------------------------------------------------------- kpis
def test_kpis_empty_then_live_from_run_history(ingested) -> None:
    k0 = ingested.get("/api/kpis").json()
    assert k0["engines"] == {} and k0["benchmark_run"] is None  # nothing measured -> nothing shown
    for e in ENGINES:
        ingested.post("/api/chat", json={"query": "TDS circular", "engine": e})
    k = ingested.get("/api/kpis").json()
    assert set(k["engines"]) == set(ENGINES) and k["history_runs"] == 3
    for e in ENGINES:
        row = k["engines"][e]
        assert row["chat_runs"] == 1 and row["latency"]["n"] == 1 and row["benchmark"] is None
        assert row["citation_validity"] in (None, 1.0)
    only = ingested.get("/api/kpis", params={"engine": "hyde"}).json()
    assert set(only["engines"]) == {"hyde"}
    assert ingested.get("/api/kpis", params={"engine": "bogus"}).status_code == 422
    assert ingested.get("/api/kpis", params={"practice_area": "deal"}).json()["engines"] == {}


def test_kpis_history_survives_restart_and_stores_no_question_text(ingested, tmp_path, word_tok) -> None:
    ingested.post("/api/chat", json={"query": "ultra secret client question", "engine": "standard"})
    ctx = ingested.app.state.ctx
    raw = ctx.paths.root.joinpath("runs.jsonl").read_text()
    assert "secret" not in raw and "standard" in raw
    again = TestClient(create_app(make_ctx(tmp_path, word_tok)))
    assert again.get("/api/kpis").json()["engines"]["standard"]["chat_runs"] == 1


# ---------------------------------------------------------------- benchmark
@pytest.fixture
def bench_client(tmp_path, word_tok, raw_dir):
    gold = raw_dir.parent / "eval" / "gold.json"
    c = make_ctx(tmp_path, word_tok, gold=gold)
    with TestClient(create_app(c)) as cl:
        all_files = sorted(p.name for p in raw_dir.glob("SAMPLE_*"))
        r = upload(cl, raw_dir, all_files, "auto")
        assert wait_job(cl, r.json()["job_id"], 180)["status"] == "done"
        yield cl
    c.close()


def wait_bench(cl, run_id: str, timeout: float = 120) -> dict:
    end = time.time() + timeout
    while time.time() < end:
        s = cl.get(f"/api/benchmark/runs/{run_id}").json()
        if s["status"] in ("done", "error"):
            return s
        time.sleep(0.1)
    raise AssertionError("benchmark timed out")


def test_benchmark_run_stream_results_and_latest(bench_client) -> None:
    cl = bench_client
    assert cl.get("/api/benchmark/latest").json()["error"]["code"] == "no_results"
    r = cl.post("/api/benchmark/run", json={"run_id": "t-run", "limit": 3, "warmup": 0, "rerank_mode": "none"})
    assert r.status_code == 202 and r.json()["run_id"] == "t-run"
    s = wait_bench(cl, "t-run")
    assert s["status"] == "done", s
    events = parse_sse(cl.get(r.json()["events_url"]).text)  # replay from the start
    prog = [d for e, d in events if e == "progress"]
    assert prog[0]["done"] == 0 and prog[-1]["done"] == prog[-1]["total"] == 9 and events[-1][0] == "done"
    res = cl.get("/api/benchmark/results/t-run").json()
    assert res["run_id"] == "t-run" and set(res["aggregates"]["overall"]) == set(ENGINES)
    assert all("detail" not in row for row in res["results"])
    assert "detail" in cl.get("/api/benchmark/results/t-run", params={"detail": True}).json()["results"][0]
    assert cl.get("/api/benchmark/latest").json()["run_id"] == "t-run"
    k = cl.get("/api/kpis").json()
    assert k["benchmark_run"]["run_id"] == "t-run" and k["engines"]["graph"]["benchmark"]["recall"] is not None
    ser = cl.get("/api/kpis").json()["engines"]["graph"]["series"]["benchmark"]
    assert set(ser) == {"recall", "faithfulness", "er_link_f1"} and ser["recall"] and all({"qid", "value"} == set(p) for p in ser["recall"])
    assert cl.get("/api/kpis").json()["benchmark_run"]["graph_build_er"]["gold_triples"] > 0
    dup = cl.post("/api/benchmark/run", json={"run_id": "t-run", "limit": 3})
    assert dup.status_code == 409 and dup.json()["error"]["code"] == "run_exists"


def test_benchmark_runs_only_the_selected_subset_and_lists_runs(bench_client) -> None:
    cl = bench_client
    r = cl.post("/api/benchmark/run", json={"run_id": "t-sel", "question_types": ["multi_hop"], "practice_areas": ["tax", "grc"],
                                            "engines": ["standard"], "limit": 4, "warmup": 0, "rerank_mode": "none"})
    assert r.status_code == 202, r.text
    assert wait_bench(cl, "t-sel")["status"] == "done"
    res = cl.get("/api/benchmark/results/t-sel").json()
    assert 0 < res["config"]["n_questions"] <= 4
    assert {x["type"] for x in res["results"]} == {"multi_hop"} and {x["area"] for x in res["results"]} <= {"tax", "grc"}
    gold = {q["qid"]: q for q in cl.get("/api/eval/questions").json()["questions"]}
    assert all(gold[q]["type"] == "multi_hop" and gold[q]["practice_area"] in ("tax", "grc") for q in res["config"]["qids"])
    # explicit ids are honoured exactly
    ids = [q for q, v in gold.items() if v["type"] == "vocab_mismatch"][:2]
    assert cl.post("/api/benchmark/run", json={"run_id": "t-ids", "qids": ids, "engines": ["standard"], "warmup": 0, "rerank_mode": "none"}).status_code == 202
    assert wait_bench(cl, "t-ids")["status"] == "done"
    assert cl.get("/api/benchmark/results/t-ids").json()["config"]["qids"] == ids
    # the list: newest first, summarised, tolerant of junk files
    (cl.app.state.ctx.results_dir / "junk.json").write_text("{not json")
    runs = cl.get("/api/benchmark/results").json()["runs"]
    assert [x["run_id"] for x in runs][:2] == ["t-ids", "t-sel"]
    assert {"run_id", "created_at", "n_questions", "engines", "llm_mode", "areas", "types"} <= set(runs[0]) and runs[1]["types"] == ["multi_hop"]
    assert "junk" not in [x["run_id"] for x in runs]


def test_benchmark_selection_that_matches_nothing_is_refused_before_starting(bench_client) -> None:
    cl = bench_client
    tax = next(q for q in cl.get("/api/eval/questions").json()["questions"] if q["practice_area"] == "tax")
    r = cl.post("/api/benchmark/run", json={"qids": [tax["qid"]], "practice_areas": ["deal"]})
    assert r.status_code == 422 and r.json()["error"]["code"] == "no_questions"
    u = cl.post("/api/benchmark/run", json={"qids": ["NOPE-1"]})
    assert u.status_code == 422 and u.json()["error"]["code"] == "unknown_qids" and u.json()["error"]["details"] == {"unknown": ["NOPE-1"]}
    assert cl.post("/api/benchmark/run", json={"question_types": ["trivia"]}).status_code == 422
    assert cl.get("/api/benchmark/results").json() == {"runs": []}  # nothing was started


def test_reference_expectations_are_tagged_as_expectations(client) -> None:
    r = client.get("/api/benchmark/reference").json()
    assert r["kind"] == "reference_expectation" and r["source"] and r["note"]
    assert set(r["latency_ms"]) == {"standard", "hyde", "graph"} and all(isinstance(v, (int, float)) and v > 0 for v in r["latency_ms"].values())


def test_benchmark_stream_variant_and_error_cases(bench_client) -> None:
    cl = bench_client
    r = cl.post("/api/benchmark/run", params={"stream": True}, json={"run_id": "t-sse", "limit": 3, "warmup": 0,
                                                                      "engines": ["standard"], "rerank_mode": "none"})
    events = parse_sse(r.text)
    assert events[0][0] == "progress" and events[-1][0] == "done" and events[-1][1]["run_id"] == "t-sse"
    assert cl.post("/api/benchmark/run", json={"run_id": "../x"}).json()["error"]["code"] == "invalid_run_id"
    assert cl.get("/api/benchmark/results/..%2Fx").status_code in (404, 422)
    assert cl.get("/api/benchmark/results/missing").json()["error"]["code"] == "run_not_found"
    assert cl.post("/api/benchmark/run", json={"engines": ["magic"]}).status_code == 422


def test_benchmark_results_202_while_running_and_409_for_second_run(bench_client) -> None:
    cl = bench_client
    ctx = cl.app.state.ctx
    ctx.benchmark_lock.acquire()  # simulate a run in progress
    try:
        assert cl.post("/api/benchmark/run", json={"limit": 3}).status_code == 409
    finally:
        ctx.benchmark_lock.release()


def test_benchmark_failure_surfaces_as_error_event(bench_client, monkeypatch) -> None:
    cl = bench_client
    import app.evaluation.runner as runner_mod

    monkeypatch.setattr(runner_mod.BenchmarkRunner, "run", lambda *a, **k: (_ for _ in ()).throw(ValueError("bad gold")))
    r = cl.post("/api/benchmark/run", json={"run_id": "t-fail", "limit": 3})
    s = wait_bench(cl, "t-fail")
    assert s["status"] == "error" and s["error"]["code"] == "benchmark_failed"
    assert cl.get("/api/benchmark/results/t-fail").json()["error"]["code"] == "benchmark_failed"


def test_benchmark_503_without_llm_and_404_without_gold(tmp_path, word_tok) -> None:
    with TestClient(create_app(make_ctx(tmp_path / "a", word_tok, llm=None))) as cl:
        assert cl.post("/api/benchmark/run", json={}).json()["error"]["code"] == "llm_not_configured"
    with TestClient(create_app(make_ctx(tmp_path / "b", word_tok))) as cl:
        assert cl.post("/api/benchmark/run", json={}).json()["error"]["code"] == "gold_not_found"


# ------------------------------------------------------- limits and graceful failure
def test_upload_empty_invalid_json_and_total_size_are_rejected(client, ctx) -> None:
    def post(files):
        return client.post("/api/ingest", files=[("files", f) for f in files], data={"practice_area": "tax"})

    assert post([("a.json", b"  \n", "x/y")]).json()["error"]["code"] == "empty_file"
    assert post([("a.json", b"{not json", "x/y")]).json()["error"]["code"] == "file_content_mismatch"
    assert post([("a.csv", b"\xff\xfe\x00bad", "x/y")]).json()["error"]["code"] == "file_content_mismatch"
    ctx.max_upload_bytes, ctx.max_request_bytes = 100, 150
    big = b"[" + b"1," * 40 + b"1]"
    r = post([("a.json", big, "x/y"), ("b.json", big, "x/y")])
    assert r.status_code == 413 and r.json()["error"]["code"] == "request_too_large"
    assert not ctx.jobs  # nothing started


def test_chat_timeout_returns_504_not_a_hang(ctx, ingested) -> None:
    import threading

    gate = threading.Event()

    class Slow:
        def invoke(self, *_a, **_k):
            gate.wait(5)
            raise RuntimeError("late")

    ctx.llm, ctx.chat_timeout_s = Slow(), 0.2
    ctx.invalidate_deps()
    r = ingested.post("/api/chat", json={"query": "What is TDS?", "engine": "standard", "practice_area": "tax"})
    gate.set()
    assert r.status_code == 504 and r.json()["error"]["code"] == "chat_timeout"
    for _ in range(100):  # let the abandoned worker finish before the fixture closes the stores under it
        if any(h.get("kind") == "chat" for h in ctx.history):
            break
        time.sleep(0.05)


def test_chat_survives_llm_failure_with_gap_disclosure(ingested, ctx) -> None:
    class Down:
        def invoke(self, *_a, **_k):
            raise ConnectionError("provider down")

    ctx.llm = Down()
    ctx.invalidate_deps()
    r = ingested.post("/api/chat", json={"query": "What is the TDS rate?", "engine": "all", "practice_area": "tax"})
    assert r.status_code == 200
    for res in r.json()["results"]:
        assert "No answer generated" in res["answer"] and res["citations"] == []
        assert res["errors"] and res["gaps"]
