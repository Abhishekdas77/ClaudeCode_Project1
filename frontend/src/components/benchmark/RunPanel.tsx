import { useEffect, useMemo, useState } from "react";
import { ENGINE_LABEL, TYPE_LABEL } from "../../benchmark/evaluation";
import { ENGINE_IDS, QUESTION_TYPES } from "../../benchmark/types";
import { formatMs } from "../../store/chatReducer";
import { PRACTICE_AREAS } from "../../store/useAppStore";
import { selection, useBenchmarkStore } from "../../store/useBenchmarkStore";
import { Badge } from "./Primitives";

const SAMPLE_SIZES = [3, 6, 12, 24];
/** Above this many (question, engine) runs the button asks for confirmation (each run makes several LLM calls). */
const CONFIRM_ABOVE_RUNS = 30;

function Check({ label, checked, onChange, disabled }: { label: string; checked: boolean; onChange: (v: boolean) => void; disabled?: boolean }) {
  return <label className="flex items-center gap-2 text-sm text-neutral-800"><input type="checkbox" checked={checked} disabled={disabled} onChange={(e) => onChange(e.target.checked)} />{label}</label>;
}
const toggle = (xs: string[], x: string, on: boolean) => (on ? [...xs, x] : xs.filter((v) => v !== x));

/** (a) Pick the question subset, run the benchmark live, follow its progress; pick any saved run to inspect. */
export function RunPanel() {
  const { form, setForm, gold, live, runs, selected, startRun, stopWatching, selectRun } = useBenchmarkStore();
  const [confirm, setConfirm] = useState(false);
  const running = live.activity === "running";
  const sel = useMemo(() => selection(form, gold.questions), [form, gold.questions]);
  const runsCount = sel.running * ENGINE_IDS.length;
  const [now, setNow] = useState(Date.now());
  useEffect(() => { if (!running) return; setNow(Date.now()); const t = setInterval(() => setNow(Date.now()), 1000); return () => clearInterval(t); }, [running]);
  const elapsed = live.startedAt ? Math.max(0, now - live.startedAt) / 1000 : 0;
  const eta = live.done > 0 && live.total > live.done ? (elapsed / live.done) * (live.total - live.done) : null;
  const goldReady = gold.state === "ok";
  const start = () => { setConfirm(false); void startRun(); };

  return (
    <section aria-label="Run a benchmark" className="rounded-lg border border-neutral-200 bg-white p-4 shadow-sm">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h2 className="text-base font-semibold text-neutral-900">Run live benchmark</h2>
          <p className="mt-0.5 max-w-xl text-sm text-neutral-600">Runs {ENGINE_IDS.map((e) => ENGINE_LABEL[e]).join(", ")} over gold questions and scores recall, faithfulness, entity-relation accuracy and latency. Nothing here is estimated: every number comes from the run.</p>
        </div>
        <label className="flex items-center gap-2 text-sm text-neutral-600">Saved runs
          <select value={selected.runId ?? ""} disabled={runs.state !== "ok" || running} onChange={(e) => e.target.value && void selectRun(e.target.value)} className="max-w-xs rounded-md border border-neutral-300 bg-white px-2 py-1.5 text-sm text-neutral-900 disabled:opacity-50">
            {runs.state !== "ok" && <option value="">{runs.state === "error" ? "Could not load runs" : "Loading…"}</option>}
            {runs.state === "ok" && runs.data.length === 0 && <option value="">No saved run yet</option>}
            {runs.state === "ok" && runs.data.map((r) => <option key={r.run_id} value={r.run_id}>{r.run_id} · {r.n_questions} q{r.llm_mode === "offline" ? " · offline" : ""}</option>)}
          </select>
        </label>
      </div>

      <fieldset disabled={running} className="mt-4 grid gap-x-8 gap-y-4 md:grid-cols-3">
        <div><legend className="text-xs font-semibold uppercase tracking-wide text-neutral-500">Practice areas</legend>
          <div className="mt-1.5 space-y-1">{PRACTICE_AREAS.map((a) => <Check key={a.value} label={a.label} checked={form.areas.includes(a.value)} onChange={(v) => setForm({ areas: toggle(form.areas, a.value, v) })} />)}</div></div>
        <div><legend className="text-xs font-semibold uppercase tracking-wide text-neutral-500">Question types</legend>
          <div className="mt-1.5 space-y-1">{QUESTION_TYPES.map((t) => <Check key={t} label={TYPE_LABEL[t]} checked={form.types.includes(t)} onChange={(v) => setForm({ types: toggle(form.types, t, v) })} />)}</div></div>
        <div className="space-y-3">
          <label className="block text-sm text-neutral-800"><span className="text-xs font-semibold uppercase tracking-wide text-neutral-500">Questions</span>
            <select value={form.limit ?? "all"} onChange={(e) => setForm({ limit: e.target.value === "all" ? null : Number(e.target.value) })} className="mt-1.5 block w-full rounded-md border border-neutral-300 bg-white px-2 py-1.5 text-sm">
              {SAMPLE_SIZES.map((n) => <option key={n} value={n}>{n} (stratified sample)</option>)}
              <option value="all">All matching questions{goldReady ? ` (${sel.matching})` : ""}</option>
            </select></label>
          <label className="block text-sm text-neutral-800"><span className="text-xs font-semibold uppercase tracking-wide text-neutral-500">Warm-up questions per engine</span>
            <select value={form.warmup} onChange={(e) => setForm({ warmup: Number(e.target.value) })} className="mt-1.5 block w-full rounded-md border border-neutral-300 bg-white px-2 py-1.5 text-sm">
              {[0, 1, 2].map((n) => <option key={n} value={n}>{n}{n === 0 ? " (cold model loads count in the latency)" : " (run and discarded)"}</option>)}
            </select></label>
        </div>
      </fieldset>

      <div className="mt-4 flex flex-wrap items-center gap-3 border-t border-neutral-100 pt-4">
        <button type="button" disabled={running || !goldReady || sel.running === 0} onClick={() => (runsCount > CONFIRM_ABOVE_RUNS ? setConfirm(true) : start())} className="rounded-md bg-accent-600 px-5 py-2 text-sm font-medium text-white hover:bg-accent-700 disabled:cursor-not-allowed disabled:opacity-40">{running ? "Running…" : "Run live benchmark"}</button>
        {running && <button type="button" onClick={stopWatching} className="rounded-md border border-neutral-300 px-3 py-2 text-sm font-medium text-neutral-700 hover:bg-neutral-50">Stop watching</button>}
        <p className="text-sm text-neutral-600">
          {gold.state === "loading" ? "Loading gold questions…" : gold.state === "unavailable" ? "This server has no gold set, so a benchmark cannot run." : gold.state === "error" ? "Could not load the gold questions." : sel.running === 0 ? <span className="text-red-700">No question matches this selection.</span> : <><strong>{sel.running}</strong> question{sel.running === 1 ? "" : "s"} × {ENGINE_IDS.length} engines = <strong>{runsCount}</strong> runs. With a real LLM each run makes several calls (HyDE passages, the answer, claim extraction, one judge call per claim): start small.</>}
        </p>
      </div>

      {confirm && (
        <div role="alertdialog" aria-label="Confirm benchmark" className="mt-3 rounded-md border border-neutral-300 bg-neutral-50 p-3 text-sm text-neutral-800">
          <p>This starts <strong>{runsCount}</strong> runs ({sel.running} questions × {ENGINE_IDS.length} engines), each with several LLM calls plus judging. It can take a long time and use credits, and it cannot be cancelled once started (you can only stop watching).</p>
          <div className="mt-2 flex gap-2"><button type="button" onClick={start} className="rounded-md bg-accent-600 px-4 py-1.5 text-sm font-medium text-white hover:bg-accent-700">Yes, run it</button><button type="button" onClick={() => setConfirm(false)} className="rounded-md border border-neutral-300 px-3 py-1.5 text-sm font-medium text-neutral-700 hover:bg-white">Cancel</button></div>
        </div>
      )}

      {live.activity !== "idle" && (
        <div className="mt-4 rounded-md border border-neutral-200 p-3">
          <div className="flex flex-wrap items-center justify-between gap-2 text-sm">
            <p role="status" className="font-medium text-neutral-800">{running ? (live.total ? `Running ${live.runId ?? ""}…` : "Starting…") : live.activity === "done" ? `Finished ${live.runId}` : live.activity === "cancelled" ? "Stopped watching" : "Failed"}</p>
            {live.total > 0 && <p className="tabular-nums text-neutral-600">{live.done}/{live.total} runs{running && ` · ${formatMs(elapsed * 1000)} elapsed${eta !== null ? ` · about ${formatMs(eta * 1000)} left` : ""}`}</p>}
          </div>
          {live.total > 0 && <div role="progressbar" aria-valuemin={0} aria-valuemax={live.total} aria-valuenow={live.done} aria-label="Benchmark progress" className="mt-2 h-2 overflow-hidden rounded-full bg-neutral-100"><div className={"h-full transition-[width] " + (live.activity === "error" ? "bg-red-500" : "bg-accent-600")} style={{ width: `${(live.done / live.total) * 100}%` }} /></div>}
          {live.log.length > 0 && <ol aria-live="polite" className="mt-2 max-h-28 overflow-y-auto font-mono text-xs text-neutral-600">{live.log.slice(-6).map((l, i) => <li key={i} className="truncate">{l}</li>)}</ol>}
          {live.activity === "cancelled" && <p className="mt-2 text-xs text-neutral-600">The benchmark keeps running on the server. Its result appears under “Saved runs” when it finishes.</p>}
          {live.activity === "error" && live.error && (
            <div role="alert" className="mt-2 text-sm text-red-800"><p className="font-medium">{live.error.message}</p>{live.error.hint && <p className="text-red-700">{live.error.hint}</p>}<p className="mt-0.5 font-mono text-[11px] text-red-600">{live.error.code}</p></div>
          )}
        </div>
      )}
      {runs.state === "ok" && selected.run?.config.llm_mode === "offline" && <p className="mt-3"><Badge tone="warn" title="This run used an extractive stand-in and a lexical proxy judge">offline run: faithfulness is a proxy</Badge></p>}
    </section>
  );
}
