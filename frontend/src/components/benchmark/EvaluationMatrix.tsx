import type { Evaluation, MatrixRow } from "../../benchmark/evaluation";
import { ENGINE_LABEL, REFERENCE_TOLERANCE, RISK_BANDS } from "../../benchmark/evaluation";
import { fmtCi, fmtStat, ms, pct } from "../../benchmark/format";
import type { EngineId } from "../../benchmark/types";
import { Badge, EngineName } from "./Primitives";

const BAND = { low: { text: "Low", tone: "good" as const }, medium: { text: "Medium", tone: "warn" as const }, high: { text: "High", tone: "bad" as const } };

function Cell({ row, engine, ev }: { row: MatrixRow; engine: EngineId; ev: Evaluation }) {
  const c = row.cells[engine];
  const win = !!row.winner?.best.includes(engine);
  if (!c) return <span className="text-neutral-400">—</span>;
  if (row.id === "usecase") return <p className="text-sm text-neutral-700">{c.text?.join(" ")}</p>;
  const kind = row.id === "latency" ? "ms" : "ratio";
  const ref = row.id === "latency" ? ev.reference?.rows.find((r) => r.engine === engine) : undefined;
  return (
    <div className={win ? "font-semibold" : ""}>
      <p className="flex items-baseline gap-1.5">
        {win && <span aria-label="leader" title={row.winner!.best.length > 1 ? "tied for best" : row.winner!.clear ? "best, clearly separated" : "best mean, but the uncertainty ranges overlap"} className="text-accent-600">★</span>}
        <span className={"text-lg tabular-nums " + (win ? "text-neutral-900" : "text-neutral-800")}>{fmtStat(c.stat, kind)}</span>
        {row.id === "latency" && <span className="text-[11px] font-normal uppercase tracking-wide text-neutral-500">measured</span>}
        {c.band && <Badge tone={BAND[c.band].tone} title={`risk bands: low ≤ ${RISK_BANDS.lowMax * 100}%, medium ≤ ${RISK_BANDS.mediumMax * 100}%`}>{BAND[c.band].text}</Badge>}
      </p>
      <p className="text-[11px] font-normal text-neutral-500">{c.stat ? `n=${c.stat.n}${fmtCi(c.stat, kind) ? ` · ${fmtCi(c.stat, kind)}` : ""}` : ""}{c.secondary && c.secondary.stat.mean !== null ? ` · ${c.secondary.label} ${pct(c.secondary.stat.mean, 0)}` : ""}</p>
      {ref?.referenceMs != null && (
        <p className="mt-1 inline-block rounded border border-dashed border-neutral-400 px-1.5 py-0.5 text-[11px] font-normal text-neutral-600" title="From the problem-statement PDF: an expectation, not a measurement">
          reference ~{ref.referenceMs.toLocaleString()} ms{ev.reference!.comparable ? (ref.ratio !== null && <> · ×{ref.ratio.toFixed(2)} · {ref.verdict}</>) : <> · not comparable (offline run)</>}
        </p>
      )}
    </div>
  );
}

function Leader({ row }: { row: MatrixRow }) {
  if (row.unavailable) return <span className="text-xs text-neutral-500">n/a</span>;
  if (!row.winner) return <span className="text-neutral-400">—</span>;
  const w = row.winner;
  return <span className="text-sm text-neutral-800">{w.best.map((e) => ENGINE_LABEL[e]).join(" = ")}<span className="block text-[11px] text-neutral-500">{w.best.length > 1 ? "tie" : w.clear ? "clear lead" : "not statistically separated"}</span></span>;
}

/** (b)+(c) The side-by-side evaluation matrix. Every number is computed from the run; reference expectations are labelled and dashed. */
export function EvaluationMatrix({ ev }: { ev: Evaluation }) {
  return (
    <section aria-label="Evaluation matrix" className="rounded-lg border border-neutral-200 bg-white shadow-sm">
      <header className="border-b border-neutral-200 px-4 py-3">
        <h3 className="text-base font-semibold text-neutral-900">Evaluation matrix</h3>
        <p className="mt-0.5 text-xs text-neutral-600">★ best mean in the row · “± pp / ms” is the 95% interval over questions · <span className="rounded border border-dashed border-neutral-400 px-1">reference</span> = expectation from the PDF, <strong>measured</strong> = this run.</p>
      </header>
      <div className="overflow-x-auto">
        <table className="w-full min-w-[46rem] border-collapse text-left">
          <thead><tr className="border-b border-neutral-200 text-sm"><th scope="col" className="px-4 py-2 font-medium text-neutral-500">Criterion</th>
            {ev.engines.map((e) => <th key={e} scope="col" className="px-4 py-2 font-semibold text-neutral-900"><EngineName engine={e} /></th>)}<th scope="col" className="px-4 py-2 font-medium text-neutral-500">Leader</th></tr></thead>
          <tbody>
            {ev.matrix.map((row) => (
              <tr key={row.id} className="border-b border-neutral-100 align-top">
                <th scope="row" className="w-52 px-4 py-3 text-sm font-medium text-neutral-800">{row.label}<span className="mt-0.5 block text-[11px] font-normal text-neutral-500">{row.id === "usecase" ? row.metric : row.metric}</span></th>
                {row.unavailable ? <td colSpan={ev.engines.length} className="px-4 py-3 text-sm text-neutral-500">{row.unavailable}</td>
                  : ev.engines.map((e) => <td key={e} className={"px-4 py-3 " + (row.winner?.best.includes(e) ? "bg-accent-50/60" : "")}><Cell row={row} engine={e} ev={ev} /></td>)}
                <td className="px-4 py-3"><Leader row={row} /></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {ev.reference && <p className="border-t border-neutral-100 px-4 py-2 text-[11px] text-neutral-500">Reading of the reference ratio: slower &gt; ×{REFERENCE_TOLERANCE.slowerAbove}, faster &lt; ×{REFERENCE_TOLERANCE.fasterBelow}, otherwise close. Reference source: {ev.reference.source ?? "not stated"}.</p>}
    </section>
  );
}

/** (c) Measured vs reference latency, with the ordering check and a plain-language reading. */
export function ReferencePanel({ ev }: { ev: Evaluation }) {
  const r = ev.reference;
  if (!r) return <section aria-label="Reference comparison" className="rounded-lg border border-dashed border-neutral-300 bg-neutral-50 p-4 text-sm text-neutral-600">No reference expectations are available on this server (<code>docs/reference_expectations.yaml</code>), so measured latency is shown on its own.</section>;
  return (
    <section aria-label="Reference comparison" className="rounded-lg border border-neutral-200 bg-white p-4 shadow-sm">
      <h3 className="text-base font-semibold text-neutral-900">Latency: measured vs reference</h3>
      <table className="mt-3 w-full text-left text-sm">
        <thead><tr className="border-b border-neutral-200 text-xs text-neutral-500"><th className="py-1.5 font-medium">Engine</th><th className="py-1.5 text-right font-medium">Measured (mean)</th><th className="py-1.5 text-right font-medium">p50 / p95</th><th className="py-1.5 text-right font-medium"><span className="rounded border border-dashed border-neutral-400 px-1">Reference</span></th><th className="py-1.5 text-right font-medium">Measured ÷ reference</th><th className="py-1.5 pl-3 font-medium">Reading</th></tr></thead>
        <tbody>{r.rows.map((x) => (
          <tr key={x.engine} className="border-b border-neutral-100 tabular-nums">
            <th scope="row" className="py-2 font-normal"><EngineName engine={x.engine} /></th>
            <td className="py-2 text-right font-semibold">{ms(x.measuredMs)}</td>
            <td className="py-2 text-right text-neutral-600">{ms(ev.perEngine[x.engine].latency.p50)} / {ms(ev.perEngine[x.engine].latency.p95)}</td>
            <td className="py-2 text-right text-neutral-600">{x.referenceMs ? `~${x.referenceMs.toLocaleString()} ms` : "—"}</td>
            <td className="py-2 text-right">{!r.comparable || x.ratio === null ? "—" : `×${x.ratio.toFixed(2)}`}</td>
            <td className="py-2 pl-3">{!r.comparable ? <Badge tone="warn">not comparable</Badge> : x.verdict ? <Badge tone={x.verdict === "close" ? "good" : x.verdict === "slower" ? "bad" : "accent"}>{x.verdict}</Badge> : "—"}</td>
          </tr>))}</tbody>
      </table>
      <p className="mt-3 text-sm text-neutral-800">{!r.comparable ? <>This is an <strong>offline run</strong>: its latency contains no real LLM time, while the reference expectations include it, so the two are not comparable. Run the benchmark with an LLM to compare.</> : r.sameOrder === null ? "Not enough engines to compare the ordering." : r.sameOrder ? <>The measured ordering <strong>matches</strong> the expected one ({r.referenceOrder.map((e) => ENGINE_LABEL[e]).join(" < ")}).</> : <>The measured ordering <strong>differs</strong> from the expectation: measured {r.measuredOrder.map((e) => ENGINE_LABEL[e]).join(" < ")}; expected {r.referenceOrder.map((e) => ENGINE_LABEL[e]).join(" < ")}.</>}</p>
      <p className="mt-1 text-xs text-neutral-500">{r.note ?? "The reference is an expectation: latency depends on the machine, the model and the network."}</p>
    </section>
  );
}
