import { Fragment, useMemo, useState } from "react";
import type { Citation } from "../../api/responses";
import { ENGINE_LABEL, TYPE_LABEL } from "../../benchmark/evaluation";
import { ms, pct } from "../../benchmark/format";
import { ENGINE_IDS, QUESTION_TYPES, type BenchRow, type BenchRun, type EngineId } from "../../benchmark/types";
import { useBenchmarkStore } from "../../store/useBenchmarkStore";
import { useChatStore } from "../../store/useChatStore";
import { Markdown } from "../Markdown";
import { Badge, EngineName } from "./Primitives";

const VERDICT: Record<string, { icon: string; cls: string; label: string }> = {
  supported: { icon: "✓", cls: "text-emerald-700", label: "supported" }, partial: { icon: "◐", cls: "text-amber-700", label: "partial" },
  unsupported: { icon: "✕", cls: "text-red-700", label: "unsupported" }, uncited: { icon: "○", cls: "text-neutral-600", label: "uncited" },
};

function Score({ label, value, tone }: { label: string; value: string; tone?: "bad" }) {
  return <div className="rounded bg-neutral-50 px-2 py-1"><dt className="text-[10px] uppercase tracking-wide text-neutral-500">{label}</dt><dd className={"text-sm font-semibold tabular-nums " + (tone === "bad" ? "text-red-700" : "text-neutral-900")}>{value}</dd></div>;
}

function EngineCard({ row, offline }: { row: BenchRow; offline: boolean }) {
  const open = useChatStore((s) => s.openCitation), active = useChatStore((s) => s.open?.chunkId ?? null);
  const d = row.detail, t = row.timings;
  if (row.error) return <article className="rounded-md border border-red-200 bg-red-50 p-3 text-sm text-red-800"><h4 className="font-semibold"><EngineName engine={row.engine} /></h4><p role="alert" className="mt-1">This run failed: {row.error}</p></article>;
  const cites: Citation[] = (d?.citations ?? []).map((c) => ({ citation_id: c.citation_id, tag: c.tag, chunk_id: c.chunk_id, doc: c.doc, page: c.page, section: c.section, snippet: c.quote ?? "" }));
  const f = d?.faithfulness;
  return (
    <article aria-label={`${ENGINE_LABEL[row.engine]} answer`} className="flex min-w-0 flex-col rounded-md border border-neutral-200 bg-white p-3">
      <h4 className="text-sm font-semibold text-neutral-900"><EngineName engine={row.engine} /></h4>
      <dl className="mt-2 grid grid-cols-3 gap-1.5">
        <Score label="Recall" value={pct(row.recall, 0)} tone={row.recall === 0 ? "bad" : undefined} />
        <Score label={offline ? "Faith. (proxy)" : "Faithfulness"} value={pct(row.faithfulness, 0)} />
        <Score label="Cit. valid" value={pct(row.citation_validity, 0)} />
        <Score label="Latency" value={ms(t?.total_ms)} />
        <Score label="LLM" value={ms(t?.llm_ms)} />
        {row.engine === "graph" && <Score label="Entity F1" value={pct(row.er_link_f1, 0)} />}
      </dl>
      <div className="mt-3 min-w-0 text-sm">{d ? (d.answer.trim() ? <Markdown text={d.answer} citations={cites} activeChunkId={active} onOpenCitation={(c) => open({ chunkId: c.chunk_id, doc: c.doc, page: c.page, section: c.section, tag: c.tag })} /> : <p className="italic text-neutral-500">No answer.</p>) : <p className="text-neutral-500">Per-question detail is not stored for this run.</p>}</div>
      {d && d.gaps.length > 0 && <p className="mt-2"><Badge tone="warn" title={d.gaps.join(" · ")}>{d.gaps.length} evidence gap note{d.gaps.length === 1 ? "" : "s"}</Badge></p>}
      {d && cites.length > 0 && <p className="mt-2 text-[11px] text-neutral-500">{cites.length} citation{cites.length === 1 ? "" : "s"}: {cites.map((c) => c.doc).filter((v, i, a) => a.indexOf(v) === i).join(", ")}</p>}
      {d && <details className="mt-2 text-xs"><summary className="cursor-pointer font-medium text-neutral-700">Recall: {d.recall.found}/{d.recall.total} gold facts retrieved</summary>
        <ul className="mt-1 space-y-0.5">{d.recall.facts.map((x, i) => <li key={i} className={x.found ? "text-emerald-800" : "text-red-700"}>{x.found ? "✓" : "✕"} {x.doc}{x.section ? ` · §${x.section}` : ""}{x.found && x.match ? ` (${x.match})` : ""}</li>)}</ul></details>}
      {f && f.claims.length > 0 && <details className="mt-1 text-xs"><summary className="cursor-pointer font-medium text-neutral-700">Faithfulness: {f.n_claims} claims judged{offline ? " (lexical proxy)" : ""} · strict {pct(f.strict, 0)}</summary>
        <ul className="mt-1 space-y-1">{f.claims.map((c, i) => { const v = VERDICT[c.verdict] ?? { icon: "?", cls: "text-neutral-600", label: c.verdict }; return <li key={i}><span className={`font-semibold ${v.cls}`} title={v.label}>{v.icon} {v.label}</span> <span className="text-neutral-700">{c.claim.slice(0, 220)}{c.claim.length > 220 ? "…" : ""}</span>{c.reason && <span className="block text-[11px] text-neutral-500">{c.reason}</span>}</li>; })}</ul></details>}
    </article>
  );
}

function QuestionRows({ run, qid, gold }: { run: BenchRun; qid: string; gold?: string }) {
  const rows = ENGINE_IDS.map((e) => run.results.find((r) => r.qid === qid && r.engine === e)).filter((r): r is BenchRow => !!r);
  return (
    <div className="space-y-3 bg-neutral-50 p-3">
      {gold && <p className="rounded-md border border-neutral-200 bg-white p-2.5 text-sm text-neutral-800"><span className="mr-1.5 text-[11px] font-semibold uppercase tracking-wide text-neutral-500">Gold reference answer</span>{gold}</p>}
      <div className="grid gap-3 xl:grid-cols-3">{rows.map((r) => <EngineCard key={r.engine} row={r} offline={run.config.llm_mode === "offline"} />)}</div>
    </div>
  );
}

/** (e) One row per question with all three engines' scores; expand for the answers, citations and judged claims. */
export function DrillDown({ run }: { run: BenchRun }) {
  const gold = useBenchmarkStore((s) => s.gold.questions);
  const [type, setType] = useState("all"), [q, setQ] = useState(""), [openIds, setOpenIds] = useState<Set<string>>(new Set());
  const offline = run.config.llm_mode === "offline";
  const questions = useMemo(() => {
    const seen = new Map<string, BenchRow>();
    for (const r of run.results) if (!seen.has(r.qid)) seen.set(r.qid, r);
    return [...seen.values()];
  }, [run]);
  const shown = questions.filter((r) => (type === "all" || r.type === type) && (!q.trim() || `${r.qid} ${r.question}`.toLowerCase().includes(q.trim().toLowerCase())));
  const best = (qid: string): EngineId[] => {
    const rs = ENGINE_IDS.map((e) => run.results.find((r) => r.qid === qid && r.engine === e)).filter((r): r is BenchRow => !!r && typeof r.recall === "number");
    const top = Math.max(...rs.map((r) => r.recall!));
    return rs.filter((r) => Math.abs(r.recall! - top) < 1e-9).map((r) => r.engine);
  };
  const toggle = (id: string) => setOpenIds((s) => { const n = new Set(s); n.has(id) ? n.delete(id) : n.add(id); return n; });
  const engines = ENGINE_IDS.filter((e) => run.config.engines.includes(e));

  return (
    <section aria-label="Per-question drill-down" className="rounded-lg border border-neutral-200 bg-white shadow-sm">
      <header className="flex flex-wrap items-center justify-between gap-3 border-b border-neutral-200 px-4 py-3">
        <div><h3 className="text-base font-semibold text-neutral-900">Per-question drill-down</h3><p className="text-xs text-neutral-600">{shown.length} of {questions.length} questions · cells show recall · faithfulness · latency · ★ = highest recall</p></div>
        <div className="flex flex-wrap items-center gap-3 text-sm">
          <label className="flex items-center gap-1.5 text-neutral-600">Type<select value={type} onChange={(e) => setType(e.target.value)} className="rounded-md border border-neutral-300 bg-white px-2 py-1 text-sm text-neutral-900"><option value="all">All</option>{QUESTION_TYPES.map((t) => <option key={t} value={t}>{TYPE_LABEL[t]}</option>)}</select></label>
          <label className="flex items-center gap-1.5 text-neutral-600"><span className="sr-only">Search questions</span><input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search questions…" className="w-48 rounded-md border border-neutral-300 px-2.5 py-1 text-sm placeholder:text-neutral-400 focus:border-accent-600" /></label>
          <button type="button" onClick={() => setOpenIds(openIds.size ? new Set() : new Set(shown.map((r) => r.qid)))} className="text-sm font-medium text-neutral-600 underline underline-offset-2">{openIds.size ? "Collapse all" : "Expand all"}</button>
        </div>
      </header>
      {shown.length === 0 ? <p className="p-6 text-center text-sm text-neutral-500">No question matches this filter.</p> : (
        <div className="overflow-x-auto">
          <table className="w-full min-w-[56rem] border-collapse text-left text-sm">
            <thead><tr className="border-b border-neutral-200 text-xs text-neutral-500"><th className="w-8 px-2 py-2"><span className="sr-only">Expand</span></th><th className="px-2 py-2 font-medium">Question</th>{engines.map((e) => <th key={e} className="px-2 py-2 font-medium"><EngineName engine={e} /></th>)}</tr></thead>
            <tbody>
              {shown.map((r) => {
                const open = openIds.has(r.qid), lead = best(r.qid);
                return (
                  <Fragment key={r.qid}>
                    <tr className={"border-b border-neutral-100 align-top " + (open ? "bg-neutral-50" : "hover:bg-neutral-50")}>
                      <td className="px-2 py-2"><button type="button" aria-expanded={open} aria-label={`${open ? "Collapse" : "Expand"} ${r.qid}`} onClick={() => toggle(r.qid)} className="rounded px-1.5 py-0.5 text-neutral-600 hover:bg-neutral-200">{open ? "▾" : "▸"}</button></td>
                      <td className="max-w-md px-2 py-2"><p className="flex flex-wrap items-center gap-1.5"><span className="font-mono text-xs text-neutral-500">{r.qid}</span><Badge>{TYPE_LABEL[r.type as keyof typeof TYPE_LABEL] ?? r.type}</Badge><Badge>{r.area}</Badge></p><p className="mt-0.5 text-neutral-900">{r.question}</p></td>
                      {engines.map((e) => {
                        const x = run.results.find((y) => y.qid === r.qid && y.engine === e);
                        return <td key={e} className={"px-2 py-2 tabular-nums " + (x && lead.includes(e) && lead.length < engines.length ? "font-semibold" : "")}>{!x ? "—" : x.error ? <span className="text-red-700">failed</span> : <>{lead.includes(e) && lead.length < engines.length && <span className="mr-1 text-accent-600" title="highest recall for this question">★</span>}{pct(x.recall, 0)} · {offline ? <span title="lexical proxy" className="text-neutral-500">{pct(x.faithfulness, 0)}*</span> : pct(x.faithfulness, 0)} · {ms(x.timings?.total_ms)}</>}</td>;
                      })}
                    </tr>
                    {open && <tr><td colSpan={engines.length + 2} className="p-0"><QuestionRows run={run} qid={r.qid} gold={gold.find((g) => g.qid === r.qid)?.ground_truth_answer} /></td></tr>}
                  </Fragment>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
      {offline && <p className="border-t border-neutral-100 px-4 py-2 text-[11px] text-neutral-500">* faithfulness from an offline lexical proxy judge, not an LLM.</p>}
    </section>
  );
}
