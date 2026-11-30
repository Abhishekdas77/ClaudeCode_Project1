import { useMemo, useState } from "react";
import type { Citation, CompareRow } from "../../api/responses";
import { useAppStore } from "../../store/useAppStore";
import { useChatStore } from "../../store/useChatStore";
import { useWorkflowStore } from "../../store/useWorkflowStore";
import { configDiff, diffChunks, kpiRows, latencyRows, wordDiff, wordSimilarity, type MetricRow } from "../../workflow/diff";
import { formatDelta, formatMetric } from "../../workflow/format";
import { Markdown } from "../Markdown";

function MetricTable({ title, rows, aLabel, bLabel }: { title: string; rows: MetricRow[]; aLabel: string; bLabel: string }) {
  return (
    <section aria-label={title} className="overflow-x-auto">
      <h4 className="text-sm font-semibold text-neutral-900">{title}</h4>
      <table className="mt-2 w-full min-w-[30rem] text-left text-sm">
        <thead><tr className="border-b border-neutral-200 text-xs uppercase tracking-wide text-neutral-500"><th className="py-1.5 pr-3 font-medium"> </th><th className="px-3 py-1.5 text-right font-medium">{aLabel}</th><th className="px-3 py-1.5 text-right font-medium">{bLabel}</th><th className="py-1.5 pl-3 text-right font-medium">Change</th></tr></thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.key} className="border-b border-neutral-100">
              <th scope="row" className="py-1.5 pr-3 font-normal text-neutral-700">{r.label}</th>
              <td className="px-3 py-1.5 text-right tabular-nums">{r.a === null ? <span title={r.missing} className="text-neutral-400">—</span> : formatMetric(r.a, r.unit)}</td>
              <td className="px-3 py-1.5 text-right tabular-nums">{r.b === null ? <span title={r.missing} className="text-neutral-400">—</span> : formatMetric(r.b, r.unit)}</td>
              <td className="py-1.5 pl-3 text-right tabular-nums text-neutral-700">{r.delta === null && r.missing ? <span className="text-xs text-neutral-400">{r.missing}</span> : formatDelta(r)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}

/** Results of "Compare variations": the same question under the current toggles vs everything on. */
export function ComparePanel() {
  const { compare, query, gold } = useWorkflowStore();
  const engine = useAppStore((s) => s.engine);
  const open = useChatStore((s) => s.open);
  const openCitation = useChatStore((s) => s.openCitation);
  const [view, setView] = useState<"diff" | "side">("diff");
  const cur = compare.rows.current, full = compare.rows.all_on;
  const onCite = (c: Citation) => openCitation({ chunkId: c.chunk_id, doc: c.doc, page: c.page, section: c.section, tag: c.tag });
  const isGold = !!compare.done?.qid || gold.questions.some((g) => g.question === query.trim());
  const chunk = useMemo(() => (cur && full ? diffChunks(cur.context, full.context) : null), [cur, full]);
  const answer = useMemo(() => (cur && full ? { segs: wordDiff(cur.answer, full.answer), sim: wordSimilarity(cur.answer, full.answer) } : null), [cur, full]);
  if (compare.activity === "idle") return null;

  const label = (p: "current" | "all_on") => (p === "current" ? "Current toggles" : "All on");
  const running = compare.activity === "running";
  return (
    <section aria-label="Comparison" className="rounded-lg border border-neutral-200 bg-white p-4 shadow-sm">
      <div className="flex items-center justify-between">
        <h3 className="text-base font-semibold text-neutral-900">Compare variations</h3>
        {running && <p role="status" className="flex items-center gap-2 text-sm text-accent-700"><span aria-hidden className="h-2 w-2 animate-pulse rounded-full bg-accent-600" />Running “{compare.phase ? label(compare.phase) : "…"}”{compare.of ? ` (${compare.phase === "all_on" ? 2 : 1} of ${compare.of})` : ""}…</p>}
      </div>

      {compare.activity === "error" && compare.error && (
        <div role="alert" className="mt-3 rounded-md border border-red-200 bg-red-50 p-3 text-sm text-red-800"><p className="font-medium">{compare.error.message}</p><p className="mt-1 font-mono text-[11px] text-red-600">{compare.error.code}</p></div>
      )}
      {compare.activity === "cancelled" && <p className="mt-3 text-sm text-neutral-500">Stopped before the comparison finished.</p>}

      {compare.done?.identical && cur && (
        <p role="note" className="mt-3 rounded-md border border-neutral-200 bg-neutral-50 px-3 py-2 text-sm text-neutral-700">Every node and edge is already on, so there is nothing to compare: this was a single run (see the answer below).</p>
      )}
      {cur && !full && !running && compare.done?.identical && <SingleRun row={cur} onCite={onCite} activeChunkId={open?.chunkId ?? null} />}

      {cur && full && chunk && answer && (
        <div className="mt-4 space-y-6">
          <section aria-label="What differs">
            <h4 className="text-sm font-semibold text-neutral-900">Configuration difference</h4>
            <p className="mt-1 text-sm text-neutral-700">
              {(() => { const d = configDiff(cur, full); return d.nodes.length + d.edges.length === 0 ? "none" : (<>Switched off in “Current toggles”: {[...d.nodes.map((n) => `${n} (node)`), ...d.edges.map((e) => `${e} (edge)`)].join(", ")}.</>); })()}
            </p>
          </section>

          <section aria-label="Retrieved chunks">
            <h4 className="text-sm font-semibold text-neutral-900">Retrieved chunks (context sent to the LLM)</h4>
            <p className="mt-1 text-sm text-neutral-600">
              {chunk.shared} shared · {chunk.onlyCurrent} only with current toggles · {chunk.onlyAllOn} only with all on{chunk.jaccard !== null && <> · overlap {(chunk.jaccard * 100).toFixed(0)}%</>}
            </p>
            {chunk.rows.length === 0 ? <p className="mt-2 text-sm text-neutral-500">Neither configuration retrieved any chunk.</p> : (
              <ul className="mt-2 divide-y divide-neutral-100 rounded-md border border-neutral-200">
                {chunk.rows.map((r) => (
                  <li key={r.chunk.chunk_id} className="flex items-start gap-3 px-3 py-2 text-sm">
                    <span className={"mt-0.5 w-28 shrink-0 rounded px-1.5 py-0.5 text-center text-[11px] font-medium " + (r.status === "shared" ? "bg-neutral-100 text-neutral-700" : r.status === "only_all_on" ? "bg-emerald-50 text-emerald-800" : "bg-red-50 text-red-800")}>
                      {r.status === "shared" ? "both" : r.status === "only_all_on" ? "only all on" : "only current"}
                    </span>
                    <span className="min-w-0 flex-1">
                      <span className="block break-words font-medium text-neutral-800">{r.chunk.doc} · {r.chunk.page != null ? `p.${r.chunk.page}` : "page n/a"}{r.chunk.section ? ` · §${r.chunk.section}` : ""}</span>
                      <span className="line-clamp-2 text-xs text-neutral-500">{r.chunk.snippet}</span>
                    </span>
                    <span className="w-24 shrink-0 text-right text-xs tabular-nums text-neutral-500">rank {r.rankA ?? "—"} → {r.rankB ?? "—"}</span>
                  </li>
                ))}
              </ul>
            )}
          </section>

          <section aria-label="Answers">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h4 className="text-sm font-semibold text-neutral-900">Answer <span className="font-normal text-neutral-500">· {(answer.sim * 100).toFixed(0)}% of the words are shared</span></h4>
              <div role="radiogroup" aria-label="Answer view" className="inline-flex rounded-md border border-neutral-300 p-0.5 text-xs">
                {(["diff", "side"] as const).map((v) => <button key={v} type="button" role="radio" aria-checked={view === v} onClick={() => setView(v)} className={"rounded px-2.5 py-1 font-medium " + (view === v ? "bg-accent-600 text-white" : "text-neutral-700 hover:bg-neutral-100")}>{v === "diff" ? "Differences" : "Side by side"}</button>)}
              </div>
            </div>
            {view === "diff" ? (
              <div className="mt-2 rounded-md border border-neutral-200 p-3 text-sm leading-relaxed">
                <p className="mb-2 text-xs text-neutral-500"><span className="rounded bg-red-100 px-1 text-red-900 line-through">only current</span> <span className="rounded bg-emerald-100 px-1 text-emerald-900">only all on</span></p>
                <p className="whitespace-pre-wrap break-words">
                  {answer.segs.map((s, i) => s.op === "eq" ? <span key={i}>{s.text}</span> : s.op === "del" ? <del key={i} className="rounded bg-red-100 text-red-900">{s.text}</del> : <ins key={i} className="rounded bg-emerald-100 text-emerald-900 no-underline">{s.text}</ins>)}
                </p>
              </div>
            ) : (
              <div className="mt-2 grid gap-4 lg:grid-cols-2">
                {([cur, full] as CompareRow[]).map((r) => (
                  <div key={r.phase} className="min-w-0 rounded-md border border-neutral-200 p-3">
                    <p className="mb-2 text-xs font-semibold uppercase tracking-wide text-neutral-500">{label(r.phase)}</p>
                    {r.answer.trim() ? <Markdown text={r.answer} citations={r.citations} activeChunkId={open?.chunkId ?? null} onOpenCitation={onCite} /> : <p className="text-sm italic text-neutral-500">No answer.</p>}
                  </div>
                ))}
              </div>
            )}
            {[cur, full].some((r) => r.gaps.length) && <p className="mt-2 text-xs text-amber-800">Evidence gaps: {label("current")}: {cur.gaps.length || "none"} · {label("all_on")}: {full.gaps.length || "none"}</p>}
          </section>

          <MetricTable title="Latency (measured, one run each)" rows={latencyRows(cur, full)} aLabel="Current toggles" bLabel="All on" />
          <MetricTable title="KPIs" rows={kpiRows(cur, full, { gold: isGold, scored: !!compare.done?.scored_faithfulness, engine })} aLabel="Current toggles" bLabel="All on" />
          <p className="text-xs text-neutral-500">
            Each configuration ran once, one after the other. Latency (network and model load) and the model’s wording vary from run to run, so small differences are not evidence on their own.
            {compare.done?.judge && <> Faithfulness judge: {compare.done.judge === "offline" ? "lexical proxy (offline, not LLM quality)" : "LLM"}.</>}
          </p>
        </div>
      )}
    </section>
  );
}

function SingleRun({ row, onCite, activeChunkId }: { row: CompareRow; onCite: (c: Citation) => void; activeChunkId: string | null }) {
  return <div className="mt-3 rounded-md border border-neutral-200 p-3">{row.answer.trim() ? <Markdown text={row.answer} citations={row.citations} activeChunkId={activeChunkId} onOpenCitation={onCite} /> : <p className="text-sm italic text-neutral-500">No answer.</p>}</div>;
}
