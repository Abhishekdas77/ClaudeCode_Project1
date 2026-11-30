import { ENGINE_LABEL, REFERENCE_TOLERANCE, RISK_BANDS, TYPE_LABEL, type Evaluation, type MatrixRow } from "./evaluation";
import { fmtStat, ms, pct } from "./format";
import type { BenchRun, EngineId } from "./types";

// ------------------------------------------------------------------------- CSV
/** One CSV cell: quoted when needed, and neutralised when a spreadsheet would run it as a formula. */
export function csvCell(v: unknown): string {
  if (v === null || v === undefined) return "";
  let s = typeof v === "number" ? (Number.isFinite(v) ? String(v) : "") : String(v);
  if (typeof v === "string" && /^[=+\-@\t\r]/.test(s)) s = `'${s}`; // CSV injection guard (a question may start with "=" or "-")
  return /[",\r\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}
const line = (cells: unknown[]) => cells.map(csvCell).join(",");

/** Every (question, engine) result with its measured scores and latency buckets. */
export function toCsv(run: BenchRun): string {
  const head = ["run_id", "qid", "type", "practice_area", "engine", "question", "retrieval_context_recall", "faithfulness", "faithfulness_strict", "citation_validity", "entity_link_f1", "relation_coverage", "retrieval_ms", "graph_traversal_ms", "llm_ms", "other_ms", "total_ms", "judge_mode", "error"];
  const rows = run.results.map((r) => [run.run_id, r.qid, r.type, r.area, r.engine, r.question, r.recall, r.faithfulness, r.faithfulness_strict, r.citation_validity, r.er_link_f1, r.er_triple_coverage,
    r.timings?.retrieval_ms, r.timings?.graph_traversal_ms, r.timings?.llm_ms, r.timings?.other_ms, r.timings?.total_ms, run.config.llm_mode, r.error]);
  return [line(head), ...rows.map(line)].join("\r\n") + "\r\n";
}

/** Per-engine aggregates (what the matrix and charts show), measured values only; the reference is a labelled column. */
export function toSummaryCsv(ev: Evaluation): string {
  const head = ["engine", "questions_ok", "failed", "recall_mean", "recall_ci95_low", "recall_ci95_high", "faithfulness_mean", "hallucination_risk", "citation_validity_mean", "entity_link_f1_mean", "latency_mean_ms", "latency_p50_ms", "latency_p95_ms", "reference_latency_ms_EXPECTATION"];
  const rows = ev.engines.map((e) => {
    const p = ev.perEngine[e], ref = ev.reference?.rows.find((r) => r.engine === e)?.referenceMs;
    return [e, p.rows, p.failed, p.recall.mean, p.recall.ci?.[0], p.recall.ci?.[1], p.faithfulness.mean, p.risk?.value, p.citationValidity.mean, p.erLinkF1.mean, p.latency.total.mean, p.latency.p50, p.latency.p95, ref];
  });
  return [line(head), ...rows.map(line)].join("\r\n") + "\r\n";
}

// ------------------------------------------------------------------------ JSON
export function toJson(run: BenchRun, ev: Evaluation, exportedAt = new Date().toISOString()): string {
  return JSON.stringify({ exported_at: exportedAt, kind: "multi-rag-benchmark-export", run, evaluation: ev }, null, 2);
}

// -------------------------------------------------------------------- Markdown
const cellText = (row: MatrixRow, e: EngineId, ev: Evaluation): string => {
  const c = row.cells[e];
  if (!c) return "—";
  if (row.id === "usecase") return c.text?.join(" ") ?? "—";
  if (row.unavailable) return "n/a";
  const win = row.winner?.best.includes(e);
  const base = fmtStat(c.stat, row.id === "latency" ? "ms" : "ratio");
  const band = c.band ? ` (${c.band})` : "";
  const sec = c.secondary && c.secondary.stat.mean !== null ? `, ${c.secondary.label} ${pct(c.secondary.stat.mean)}` : "";
  void ev;
  return `${win ? `**${base}** ★` : base}${band}${sec}`;
};

/** A self-contained report: verdict, the matrix (measured), the reference comparison (labelled), KPI and per-question tables. */
export function toMarkdown(run: BenchRun, ev: Evaluation, generatedAt = new Date().toISOString()): string {
  const E = ev.engines, c = run.config;
  const L: string[] = [];
  L.push(`# Multi-RAG benchmark report: ${run.run_id}`, "");
  L.push(`- Generated: ${generatedAt}`, `- Run: ${run.created_at}${run.duration_s ? `, ${Math.round(run.duration_s)} s` : ""}`, `- Questions: ${c.n_questions} per engine · mode: **${c.llm_mode === "llm" ? "LLM" : "OFFLINE"}** · judge: ${c.judge} · rerank: ${c.rerank_mode} · warm-up: ${c.warmup} · concurrency: ${c.concurrency}`,
    `- Hyperparameters: ${Object.entries(c.hyperparams).map(([k, v]) => `${k}=${v}`).join(", ")}`, "");
  if (c.llm_mode === "offline") L.push("> **Offline run.** Answers came from an extractive stand-in and faithfulness from a lexical proxy: not LLM quality. Only recall, entity-relation numbers and retrieval-side latency are meaningful.", "");
  L.push("## Verdict", "", `**${ev.verdict.headline}**`, "", ...ev.verdict.bullets.map((b) => `- ${b}`), "");
  L.push("## Evaluation matrix (measured)", "", "★ = best mean for the row (ties share it). Values are means over the questions of the run.", "");
  L.push(`| Row | ${E.map((e) => ENGINE_LABEL[e]).join(" | ")} | Leader |`, `|---|${E.map(() => "---").join("|")}|---|`);
  for (const r of ev.matrix) {
    const lead = r.unavailable ? `n/a: ${r.unavailable}` : r.winner ? `${r.winner.best.map((e) => ENGINE_LABEL[e]).join(" = ")}${r.winner.best.length === 1 ? (r.winner.clear ? " (clear)" : " (not statistically separated)") : " (tie)"}` : "";
    L.push(`| ${r.label} | ${E.map((e) => cellText(r, e, ev)).join(" | ")} | ${lead} |`);
  }
  L.push("", `Hallucination risk = 1 − measured faithfulness; bands: low ≤ ${RISK_BANDS.lowMax * 100}%, medium ≤ ${RISK_BANDS.mediumMax * 100}%, high above.`, "");
  L.push("## Latency: measured vs reference", "");
  L.push("| Engine | Measured mean | p50 | p95 | Reference (PDF expectation) | Measured / reference | Reading |", "|---|---|---|---|---|---|---|");
  for (const e of E) {
    const p = ev.perEngine[e], r = ev.reference?.rows.find((x) => x.engine === e);
    L.push(`| ${ENGINE_LABEL[e]} | **measured** ${ms(p.latency.total.mean)} | ${ms(p.latency.p50)} | ${ms(p.latency.p95)} | ${r?.referenceMs ? `*reference* ~${r.referenceMs} ms` : "—"} | ${ev.reference?.comparable && r?.ratio ? `×${r.ratio.toFixed(2)}` : "—"} | ${ev.reference && !ev.reference.comparable ? "not comparable (offline)" : r?.verdict ?? "—"} |`);
  }
  L.push("", ev.reference ? `The reference column holds expectations from the problem statement (${ev.reference.source ?? "source not stated"}), not measurements. Reading: slower > ×${REFERENCE_TOLERANCE.slowerAbove}, faster < ×${REFERENCE_TOLERANCE.fasterBelow}, otherwise close. ${ev.reference.note ?? ""}` : "No reference expectations were available.", "");
  L.push("## KPIs per engine (measured)", "", "| KPI | " + E.map((e) => ENGINE_LABEL[e]).join(" | ") + " |", "|---|" + E.map(() => "---").join("|") + "|");
  const kpi = (label: string, f: (e: EngineId) => string) => L.push(`| ${label} | ${E.map(f).join(" | ")} |`);
  kpi("Retrieval context recall", (e) => fmtStat(ev.perEngine[e].recall, "ratio"));
  kpi("Faithfulness", (e) => (c.llm_mode === "offline" ? "n/a (offline proxy)" : fmtStat(ev.perEngine[e].faithfulness, "ratio")));
  kpi("Entity-relation (linking F1)", (e) => (ev.perEngine[e].erLinkF1.n ? fmtStat(ev.perEngine[e].erLinkF1, "ratio") : "n/a (graph engine only)"));
  kpi("Mean latency", (e) => ms(ev.perEngine[e].latency.total.mean));
  L.push("", "## Caveats", "", ...ev.verdict.caveats.map((x) => `- ${x}`), "");
  L.push("## Appendix: per-question scores", "", `| Question | Type | ${E.map((e) => `${ENGINE_LABEL[e]} recall / faith. / ms`).join(" | ")} |`, `|---|---|${E.map(() => "---").join("|")}|`);
  const qids = [...new Set(run.results.map((r) => r.qid))];
  for (const q of qids) {
    const rs = run.results.filter((r) => r.qid === q), first = rs[0]!;
    L.push(`| ${q}: ${first.question.replace(/\|/g, "\\|").replace(/\s+/g, " ").slice(0, 90)} | ${TYPE_LABEL[first.type as keyof typeof TYPE_LABEL] ?? first.type} | ${E.map((e) => { const r = rs.find((x) => x.engine === e); return !r ? "—" : r.error ? "failed" : `${pct(r.recall, 0)} / ${c.llm_mode === "offline" ? "n/a" : pct(r.faithfulness, 0)} / ${r.timings?.total_ms !== undefined ? Math.round(r.timings.total_ms) : "—"}`; }).join(" | ")} |`);
  }
  return L.join("\n") + "\n";
}

/** Trigger a browser download (a Blob URL is revoked straight after the click). */
export function download(filename: string, mime: string, content: string): void {
  const url = URL.createObjectURL(new Blob([content], { type: `${mime};charset=utf-8` }));
  const a = Object.assign(document.createElement("a"), { href: url, download: filename });
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 0);
}
export const safeName = (runId: string) => runId.replace(/[^A-Za-z0-9_.-]/g, "_");
