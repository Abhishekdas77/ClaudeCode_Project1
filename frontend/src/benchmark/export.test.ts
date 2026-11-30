import { describe, expect, it } from "vitest";
import { buildEvaluation } from "./evaluation";
import { csvCell, safeName, toCsv, toJson, toMarkdown, toSummaryCsv } from "./export";
import type { BenchRun, ReferenceExpectations } from "./types";

const REF: ReferenceExpectations = { kind: "reference_expectation", source: "PDF", note: "expectations", latency_ms: { standard: 450, hyde: 1200, graph: 850 } };
const mk = (mode: "llm" | "offline" = "llm"): BenchRun => ({
  run_id: "r|1", created_at: "2026-01-01T00:00:00Z", duration_s: 12, config: { engines: ["standard", "hyde", "graph"], n_questions: 2, qids: ["A", "B"], concurrency: 1, warmup: 1, rerank_mode: "none", llm_mode: mode, judge: "judge", hyperparams: { chunk_size: 600 } }, graph_build_er: null,
  results: (["standard", "hyde", "graph"] as const).flatMap((engine, k) => [["A", "simple_keyword", '=SUM(1,1) "quoted", question'], ["B", "multi_hop", "plain | pipe\nnewline"]].map(([qid, type, question]) => ({
    qid: qid!, type: type!, area: "tax", engine, question: question!, recall: 0.5 + k * 0.2, faithfulness: 1 - k * 0.1, citation_validity: 1, er_link_f1: engine === "graph" ? 0.4 : null, er_triple_coverage: null, timings: { total_ms: 300 + k * 400, retrieval_ms: 10, llm_ms: 20, graph_traversal_ms: 0, other_ms: 1 } }))) });

describe("CSV", () => {
  it("quotes what needs quoting and neutralises spreadsheet formulas", () => {
    expect(csvCell('say "hi", ok')).toBe('"say ""hi"", ok"');
    expect(csvCell("a\nb")).toBe('"a\nb"');
    expect(csvCell("=HYPERLINK(1)")).toBe("'=HYPERLINK(1)");
    expect(csvCell("-2+3")).toBe("'-2+3");
    expect(csvCell("@cmd")).toBe("'@cmd");
    expect(csvCell(-0.5)).toBe("-0.5"); // a real negative number is not a formula
    expect([csvCell(null), csvCell(undefined), csvCell(NaN)]).toEqual(["", "", ""]);
    expect(csvCell(0)).toBe("0");
  });
  it("has one row per (question, engine) with measured values only", () => {
    const rows = toCsv(mk()).trim().split("\r\n");
    expect(rows).toHaveLength(1 + 6);
    expect(rows[0]).toContain("retrieval_context_recall");
    expect(rows[1]).toContain("'=SUM(1,1)"); // the question that starts with '=' is defused, and quoted for its comma
    expect(rows.join("\n")).not.toMatch(/\b450\b|\b1200\b|\b850\b/); // the reference never appears among measured rows
  });
  it("summary CSV labels the reference column as an expectation", () => {
    const csv = toSummaryCsv(buildEvaluation(mk(), REF));
    const [head, std] = csv.trim().split("\r\n");
    expect(head).toContain("reference_latency_ms_EXPECTATION");
    expect(std!.split(",").at(-1)).toBe("450");
    expect(std!.split(",")[10]).toBe("300"); // measured mean latency of standard
  });
});

describe("Markdown report", () => {
  const run = mk(), ev = buildEvaluation(run, REF);
  const md = toMarkdown(run, ev, "NOW");
  it("labels measured and reference separately and keeps the verdict, matrix and caveats", () => {
    expect(md).toMatch(/^# Multi-RAG benchmark report: r\|1/);
    expect(md).toContain("## Verdict");
    expect(md).toContain("| Row | Standard RAG | HyDE RAG | Graph RAG | Leader |");
    for (const label of ["Simple keyword queries", "Multi-hop relational queries", "Domain vocabulary mismatch", "Average latency", "Hallucination risk", "Best enterprise use case"]) expect(md).toContain(`| ${label} |`);
    expect(md).toContain("**measured** 300 ms");
    expect(md).toContain("*reference* ~450 ms");
    expect(md).toMatch(/expectations from the problem statement .*not measurements/);
    expect(md).toContain("## Caveats");
  });
  it("marks winners and escapes table-breaking characters in questions", () => {
    expect(md).toMatch(/\*\*.*%\*\* ★/);
    expect(md).toContain("plain \\| pipe newline");
    expect(md.split("\n").filter((l) => l.startsWith("| B:")).length).toBe(1);
  });
  it("an offline run is flagged at the top and never reports faithfulness as a result", () => {
    const off = toMarkdown(mk("offline"), buildEvaluation(mk("offline"), REF), "NOW");
    expect(off).toMatch(/> \*\*Offline run\.\*\*/);
    expect(off).toContain("n/a (offline proxy)");
    expect(off).toContain("| Hallucination risk | n/a | n/a | n/a |");
  });
  it("without a reference it says so", () => {
    expect(toMarkdown(run, buildEvaluation(run, null), "NOW")).toContain("No reference expectations were available.");
  });
});

describe("JSON export", () => {
  it("contains the raw run and the computed evaluation, and is valid JSON", () => {
    const run = mk(), j = JSON.parse(toJson(run, buildEvaluation(run, REF), "T"));
    expect(j.kind).toBe("multi-rag-benchmark-export");
    expect(j.run.results).toHaveLength(6);
    expect(j.evaluation.perEngine.graph.recall.mean).toBeCloseTo(0.9, 10);
    expect(j.exported_at).toBe("T");
  });
  it("file names are safe", () => {
    expect(safeName("run 1/../x")).toBe("run_1_.._x");
  });
});
