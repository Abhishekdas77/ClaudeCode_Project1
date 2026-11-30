import { useEffect, useMemo } from "react";
import type { Citation } from "../../api/responses";
import { ENGINES, PRACTICE_AREAS, useAppStore } from "../../store/useAppStore";
import { useChatStore } from "../../store/useChatStore";
import { goldFor, useWorkflowStore } from "../../store/useWorkflowStore";
import { AnswerFooter } from "../AnswerFooter";
import { Markdown } from "../Markdown";

/** Test-query box: run the pipeline (the DAG animates), or compare the current toggles with everything on. */
export function RunPanel() {
  const { engine, practiceArea } = useAppStore();
  const w = useWorkflowStore();
  const { run, compare, gold } = w;
  const open = useChatStore((s) => s.open);
  const openCitation = useChatStore((s) => s.openCitation);
  const busy = run.activity === "running" || compare.activity === "running";
  const q = goldFor(w.query, gold.questions);
  const engineLabel = ENGINES.find((e) => e.value === engine)?.label;
  const areaLabel = PRACTICE_AREAS.find((a) => a.value === practiceArea)?.label;
  useEffect(() => { void w.loadGold(); }, []); // eslint-disable-line react-hooks/exhaustive-deps
  const byArea = useMemo(() => {
    const m = new Map<string, typeof gold.questions>();
    for (const g of gold.questions) m.set(g.practice_area, [...(m.get(g.practice_area) ?? []), g]);
    return [...m];
  }, [gold.questions]);
  const onCite = (c: Citation) => openCitation({ chunkId: c.chunk_id, doc: c.doc, page: c.page, section: c.section, tag: c.tag });
  const r = run.result;

  return (
    <section aria-label="Test query" className="rounded-lg border border-neutral-200 bg-white p-4 shadow-sm">
      <div className="flex flex-wrap items-end gap-3">
        <div className="min-w-[18rem] flex-1">
          <label htmlFor="wf-query" className="text-xs font-semibold uppercase tracking-wide text-neutral-500">Test query</label>
          <textarea id="wf-query" rows={2} value={w.query} maxLength={4000} onChange={(e) => w.setQuery(e.target.value)}
            onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); if (!busy) void w.runQuery(engine, practiceArea); } }}
            placeholder="Ask something to watch the pipeline run…"
            className="mt-1 w-full resize-y rounded-md border border-neutral-300 px-3 py-2 text-sm placeholder:text-neutral-400 focus:border-accent-600" />
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button type="button" disabled={busy || !w.query.trim()} onClick={() => void w.runQuery(engine, practiceArea)} className="rounded-md bg-accent-600 px-4 py-2 text-sm font-medium text-white hover:bg-accent-700 disabled:cursor-not-allowed disabled:opacity-40">
            {run.activity === "running" ? "Running…" : "Run pipeline"}
          </button>
          <button type="button" disabled={busy || !w.query.trim()} onClick={() => void w.compareVariations(engine, practiceArea)}
            title="Runs the same question with the current toggles and then with every node and edge on, and shows what changed"
            className="rounded-md border border-accent-600 px-4 py-2 text-sm font-medium text-accent-700 hover:bg-accent-50 disabled:cursor-not-allowed disabled:opacity-40">
            {compare.activity === "running" ? "Comparing…" : "Compare variations"}
          </button>
          {busy && <button type="button" onClick={w.stop} className="rounded-md border border-neutral-300 px-3 py-2 text-sm font-medium text-neutral-700 hover:bg-neutral-50">Stop</button>}
        </div>
      </div>
      <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-2 text-sm text-neutral-600">
        <label className="flex items-center gap-2">
          Gold question
          <select value={q?.qid ?? ""} disabled={gold.state !== "ok"} onChange={(e) => { const g = gold.questions.find((x) => x.qid === e.target.value); if (g) w.setQuery(g.question); }}
            className="max-w-sm rounded-md border border-neutral-300 bg-white px-2 py-1.5 text-sm text-neutral-900 disabled:opacity-50">
            <option value="">{gold.state === "loading" ? "Loading…" : gold.state === "ok" ? "Pick one to score recall…" : "Not available on this server"}</option>
            {byArea.map(([area, qs]) => <optgroup key={area} label={area.toUpperCase()}>{qs.map((g) => <option key={g.qid} value={g.qid}>{g.qid} · {g.question.slice(0, 70)}</option>)}</optgroup>)}
          </select>
        </label>
        <label className="flex items-center gap-2"><input type="checkbox" checked={w.score} onChange={(e) => w.setScore(e.target.checked)} /> Score faithfulness in comparisons <span className="text-xs text-neutral-500">(extra LLM calls)</span></label>
        <span className="text-xs text-neutral-500">{engineLabel} engine · {areaLabel} guardrails{q ? ` · gold question ${q.qid}` : ""}. Toggles are global: they also apply to the chat tab.</span>
      </div>

      {run.activity === "error" && run.error && (
        <div role="alert" className="mt-4 rounded-md border border-red-200 bg-red-50 p-3 text-sm text-red-800">
          <p className="font-medium">{run.error.message}</p>{run.error.hint && <p className="mt-0.5 text-red-700">{run.error.hint}</p>}
          <p className="mt-1 font-mono text-[11px] text-red-600">{run.error.code}</p>
        </div>
      )}
      {run.activity === "cancelled" && <p className="mt-4 text-sm text-neutral-500">Stopped. The server may still finish the run.</p>}
      {r && (run.activity === "done" || run.activity === "error") && (
        <div className="mt-4 rounded-md border border-neutral-200 p-4">
          {r.answer.trim() ? <Markdown text={r.answer} citations={r.citations} activeChunkId={open?.chunkId ?? null} onOpenCitation={onCite} /> : <p className="text-sm italic text-neutral-500">No answer was generated (is Synthesis switched off?).</p>}
          <AnswerFooter result={r} />
        </div>
      )}
    </section>
  );
}
