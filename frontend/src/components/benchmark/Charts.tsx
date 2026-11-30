import { useMemo, useState } from "react";
import { barPanels, ENGINE_COLOR, logPos, logTicks, polar, polygonPoints, radarModel, suggestLogScale, type BarPanel } from "../../benchmark/charts";
import { ENGINE_LABEL, type Evaluation } from "../../benchmark/evaluation";
import { fmtCi, fmtStat, ms, pct } from "../../benchmark/format";
import { niceTicks } from "../../benchmark/stats";
import type { EngineId } from "../../benchmark/types";
import { EngineMark, EngineName } from "./Primitives";

const INK = "#262626", MUTED = "#737373", GRID = "#e5e5e5", AXIS = "#a3a3a3";

// ------------------------------------------------------------- grouped bars (one panel per KPI)
const PW = 270, PH = 210, M = { l: 44, r: 10, t: 26, b: 38 };

function BarPanelSvg({ p }: { p: BarPanel }) {
  const n = p.bars.length, iw = PW - M.l - M.r, ih = PH - M.t - M.b;
  const top = Math.max(0, ...p.bars.map((b) => Math.max(b.stat?.mean ?? 0, b.stat?.ci?.[1] ?? 0)));
  const ticks = p.kind === "ratio" ? [0, 0.25, 0.5, 0.75, 1] : niceTicks(top * 1.05);
  const max = p.kind === "ratio" ? 1 : ticks.at(-1)!;
  const y = (v: number) => M.t + ih - (Math.min(v, max) / max) * ih;
  const slot = iw / n, bw = Math.min(46, slot * 0.62);
  const summary = `${p.title}: ${p.bars.map((b) => `${ENGINE_LABEL[b.engine]} ${b.stat ? fmtStat(b.stat, p.kind) : b.note ?? "not measured"}`).join(", ")}`;
  return (
    <figure className="min-w-0">
      <figcaption className="mb-1 text-sm font-semibold text-neutral-900">{p.title}<span className="ml-1.5 text-[11px] font-normal text-neutral-500">{p.direction === "lower" ? "lower is better" : "higher is better"}</span></figcaption>
      <svg role="img" aria-label={summary} viewBox={`0 0 ${PW} ${PH}`} className="w-full">
        {ticks.map((t) => (<g key={t}><line x1={M.l} x2={PW - M.r} y1={y(t)} y2={y(t)} stroke={t === 0 ? AXIS : GRID} strokeWidth="1" /><text x={M.l - 6} y={y(t) + 3.5} textAnchor="end" fontSize="10" fill={MUTED}>{p.kind === "ratio" ? `${t * 100}%` : ms(t)}</text></g>))}
        {p.bars.map((b, i) => {
          const cx = M.l + slot * i + slot / 2, v = b.stat?.mean ?? null, win = p.winners.includes(b.engine);
          return (
            <g key={b.engine}>
              {v === null ? <text x={cx} y={y(0) - 8} textAnchor="middle" fontSize="11" fill={MUTED}>{b.note ?? "n/a"}</text> : (
                <>
                  <rect x={cx - bw / 2} y={y(v)} width={bw} height={Math.max(0, y(0) - y(v))} rx="3" fill={ENGINE_COLOR[b.engine]}><title>{`${ENGINE_LABEL[b.engine]}: ${fmtStat(b.stat, p.kind)} ${fmtCi(b.stat, p.kind)} (n=${b.stat!.n})`}</title></rect>
                  {b.stat!.ci && <g stroke={INK} strokeWidth="1"><line x1={cx} x2={cx} y1={y(Math.max(0, b.stat!.ci[0]))} y2={y(b.stat!.ci[1])} /><line x1={cx - 4} x2={cx + 4} y1={y(b.stat!.ci[1])} y2={y(b.stat!.ci[1])} /><line x1={cx - 4} x2={cx + 4} y1={y(Math.max(0, b.stat!.ci[0]))} y2={y(Math.max(0, b.stat!.ci[0]))} /></g>}
                  <text x={cx} y={Math.max(11, y(Math.max(v, b.stat!.ci?.[1] ?? v)) - 6)} textAnchor="middle" fontSize="11" fontWeight={win ? 700 : 500} fill={INK}>{win ? "★ " : ""}{fmtStat(b.stat, p.kind)}</text>
                </>
              )}
              <text x={cx} y={PH - 16} textAnchor="middle" fontSize="10.5" fill={INK}>{ENGINE_LABEL[b.engine].replace(" RAG", "")}</text>
              <text x={cx} y={PH - 4} textAnchor="middle" fontSize="9" fill={MUTED}>{b.stat ? `n=${b.stat.n}` : ""}</text>
            </g>
          );
        })}
      </svg>
      {p.unavailable && <p className="mt-1 text-[11px] text-neutral-500">{p.unavailable}</p>}
    </figure>
  );
}

/** (d) Grouped bars for the four KPIs: small multiples (different units never share an axis). Whiskers = 95% interval over questions. */
export function KpiBars({ ev }: { ev: Evaluation }) {
  const panels = useMemo(() => barPanels(ev), [ev]);
  return (
    <section aria-label="KPI bars" className="rounded-lg border border-neutral-200 bg-white p-4 shadow-sm print:break-inside-avoid">
      <h3 className="text-base font-semibold text-neutral-900">The four KPIs</h3>
      <p className="mb-2 text-xs text-neutral-500">Means over the run's questions; whiskers are 95% intervals; ★ = best. Entity-relation accuracy exists only for the Graph engine.</p>
      <Legend engines={ev.engines} />
      <div className="mt-2 grid gap-4 sm:grid-cols-2 xl:grid-cols-4">{panels.map((p) => <BarPanelSvg key={p.id} p={p} />)}</div>
    </section>
  );
}
const Legend = ({ engines }: { engines: EngineId[] }) => <ul className="flex flex-wrap gap-x-5 gap-y-1 text-xs text-neutral-700" aria-label="Legend">{engines.map((e) => <li key={e}><EngineName engine={e} /></li>)}</ul>;

// ------------------------------------------------------------------------------------- radar
const RW = 520, RH = 340, CX = RW / 2, CY = 172, R = 112;
function Mark({ engine, x, y }: { engine: EngineId; x: number; y: number }) {
  const c = ENGINE_COLOR[engine];
  return engine === "standard" ? <circle cx={x} cy={y} r="4" fill={c} stroke="#fff" strokeWidth="1" /> : engine === "hyde" ? <rect x={x - 3.5} y={y - 3.5} width="7" height="7" fill={c} stroke="#fff" strokeWidth="1" /> : <path d={`M${x} ${y - 5} L${x + 5} ${y} L${x} ${y + 5} L${x - 5} ${y} Z`} fill={c} stroke="#fff" strokeWidth="1" />;
}
/** (d) Radar over recall per question type, faithfulness and relative speed (all 0-100%). */
export function RadarChart({ ev }: { ev: Evaluation }) {
  const m = useMemo(() => radarModel(ev), [ev]);
  const n = m.axes.length;
  return (
    <section aria-label="Radar chart" className="rounded-lg border border-neutral-200 bg-white p-4 shadow-sm print:break-inside-avoid">
      <h3 className="text-base font-semibold text-neutral-900">Strengths at a glance</h3>
      <p className="mb-1 text-xs text-neutral-500">Axes are 0-100%: recall per question type, faithfulness, and speed (fastest engine's mean latency ÷ this engine's).</p>
      {n < 3 ? <p className="py-8 text-center text-sm text-neutral-500">Not enough comparable axes for a radar chart ({n} measured for every engine).{m.notes.length > 0 && <span className="mt-1 block text-xs">{m.notes.join(" ")}</span>}</p> : (
        <>
          <Legend engines={ev.engines} />
          <svg role="img" aria-label={`Radar: ${m.series.map((s) => `${ENGINE_LABEL[s.engine]} ${m.axes.map((a, i) => `${a.label} ${pct(s.values[i])}`).join(", ")}`).join("; ")}`} viewBox={`0 0 ${RW} ${RH}`} className="mx-auto mt-1 w-full max-w-xl">
            {[0.25, 0.5, 0.75, 1].map((r) => (<g key={r}><polygon points={m.axes.map((_, k) => { const p = polar(CX, CY, R * r, k, n); return `${p.x.toFixed(1)},${p.y.toFixed(1)}`; }).join(" ")} fill="none" stroke={GRID} /><text x={CX + 3} y={CY - R * r - 2} fontSize="9" fill={MUTED}>{r * 100}%</text></g>))}
            {m.axes.map((a, k) => { const e = polar(CX, CY, R, k, n), l = polar(CX, CY, R + 20, k, n); return (<g key={a.id}><line x1={CX} y1={CY} x2={e.x} y2={e.y} stroke={GRID} /><text x={l.x} y={l.y + 3} fontSize="12" fill={INK} textAnchor={Math.abs(l.x - CX) < 8 ? "middle" : l.x > CX ? "start" : "end"}>{a.label}</text></g>); })}
            {m.series.map((s) => <polygon key={s.engine} points={polygonPoints(s.values, CX, CY, R)} fill={ENGINE_COLOR[s.engine]} fillOpacity="0.1" stroke={ENGINE_COLOR[s.engine]} strokeWidth="1.75" strokeLinejoin="round" />)}
            {m.series.map((s) => s.values.map((v, k) => { const p = polar(CX, CY, R * Math.min(1, v), k, n); return <g key={`${s.engine}${k}`}><Mark engine={s.engine} x={p.x} y={p.y} /><title>{`${ENGINE_LABEL[s.engine]} · ${m.axes[k]!.label}: ${pct(v)}`}</title></g>; }))}
          </svg>
          {m.notes.length > 0 && <p className="text-[11px] text-neutral-500">{m.notes.join(" ")}</p>}
          <details className="mt-1 text-xs"><summary className="cursor-pointer text-neutral-600">Values as a table</summary>
            <table className="mt-1 w-full text-left tabular-nums"><thead><tr className="text-neutral-500"><th className="font-medium">Axis</th>{ev.engines.map((e) => <th key={e} className="text-right font-medium">{ENGINE_LABEL[e].replace(" RAG", "")}</th>)}</tr></thead>
              <tbody>{m.axes.map((a, k) => <tr key={a.id} className="border-t border-neutral-100"><th className="font-normal text-neutral-700">{a.label}</th>{m.series.map((s) => <td key={s.engine} className="text-right">{pct(s.values[k])}</td>)}</tr>)}</tbody></table></details>
        </>
      )}
    </section>
  );
}

// ----------------------------------------------------------------------------- latency box plot
const BW = 680, ROW = 70, BM = { l: 104, r: 24, t: 20, b: 34 };
/** (d) Latency distribution per engine (box = quartiles, whiskers = 1.5 IQR, dots = outliers). The dashed line is the reference expectation. */
export function LatencyBoxPlot({ ev }: { ev: Evaluation }) {
  const rows = ev.engines.filter((e) => ev.perEngine[e].latency.box);
  const suggested = suggestLogScale(rows.map((e) => ev.perEngine[e].latency.box!.median));
  const [override, setOverride] = useState<boolean | null>(null);
  const log = override ?? suggested;
  const refs = ev.reference?.comparable ? ev.reference.rows : []; // an offline run's latency is not comparable with the expectations: no reference lines
  const maxMs = Math.max(1, ...rows.map((e) => ev.perEngine[e].latency.box!.max), ...refs.map((r) => r.referenceMs ?? 0));
  const ticks = log ? logTicks(maxMs) : niceTicks(maxMs * 1.04), top = ticks.at(-1)!;
  const H = BM.t + rows.length * ROW + BM.b, iw = BW - BM.l - BM.r, x = (v: number) => BM.l + (log ? logPos(v, top) : v / top) * iw;
  return (
    <section aria-label="Latency box plot" className="rounded-lg border border-neutral-200 bg-white p-4 shadow-sm print:break-inside-avoid">
      <div className="flex items-start justify-between gap-2"><h3 className="text-base font-semibold text-neutral-900">Latency distribution <span className="text-xs font-normal text-neutral-500">· measured per question</span></h3>
        <label className="flex shrink-0 items-center gap-1.5 text-xs text-neutral-600 print:hidden"><input type="checkbox" checked={log} onChange={(e) => setOverride(e.target.checked)} />log scale{suggested && override === null ? " (auto)" : ""}</label></div>
      <p className="mb-1 text-xs text-neutral-500">Box = middle 50%, line = median, whiskers = up to 1.5× the box, dots = outliers. {ev.reference?.comparable ? <><span className="rounded border border-dashed border-neutral-400 px-1 text-neutral-700">dashed line</span> = reference expectation from the PDF (not measured).</> : ev.reference ? "Reference lines are not drawn: this offline run has no real LLM time." : null}</p>
      {rows.length === 0 ? <p className="py-8 text-center text-sm text-neutral-500">No latency was measured.</p> : (
        <svg role="img" aria-label={`Latency per engine: ${rows.map((e) => `${ENGINE_LABEL[e]} median ${ms(ev.perEngine[e].latency.box!.median)}, p95 ${ms(ev.perEngine[e].latency.p95)}`).join("; ")}`} viewBox={`0 0 ${BW} ${H}`} className="w-full">
          {ticks.map((t) => <g key={t}><line x1={x(t)} x2={x(t)} y1={BM.t} y2={H - BM.b} stroke={t === 0 ? AXIS : GRID} /><text x={x(t)} y={H - BM.b + 14} textAnchor="middle" fontSize="10" fill={MUTED}>{ms(t)}</text></g>)}
          {rows.map((e, i) => {
            const b = ev.perEngine[e].latency.box!, cy = BM.t + ROW * i + ROW / 2, c = ENGINE_COLOR[e], ref = refs.find((r) => r.engine === e)?.referenceMs;
            const w = Math.max(2, x(b.q3) - x(b.q1));
            return (
              <g key={e}>
                <text x={BM.l - 10} y={cy + 1} textAnchor="end" fontSize="11.5" fontWeight="600" fill={INK}>{ENGINE_LABEL[e].replace(" RAG", "")}</text>
                <line x1={x(b.lowWhisker)} x2={x(b.q1)} y1={cy} y2={cy} stroke={c} strokeWidth="1.5" /><line x1={x(b.q3)} x2={x(b.highWhisker)} y1={cy} y2={cy} stroke={c} strokeWidth="1.5" />
                <line x1={x(b.lowWhisker)} x2={x(b.lowWhisker)} y1={cy - 5} y2={cy + 5} stroke={c} strokeWidth="1.5" /><line x1={x(b.highWhisker)} x2={x(b.highWhisker)} y1={cy - 5} y2={cy + 5} stroke={c} strokeWidth="1.5" />
                <rect x={x(b.q1)} y={cy - 12} width={w} height="24" rx="2" fill={c} fillOpacity="0.28" stroke={c} strokeWidth="1.5"><title>{`${ENGINE_LABEL[e]} · q1 ${ms(b.q1)} · median ${ms(b.median)} · q3 ${ms(b.q3)} · n=${b.n}`}</title></rect>
                <line x1={x(b.median)} x2={x(b.median)} y1={cy - 12} y2={cy + 12} stroke={c} strokeWidth="3" />
                {b.outliers.map((o, k) => <circle key={k} cx={x(o)} cy={cy} r="3" fill="none" stroke={c} strokeWidth="1.5"><title>{`outlier ${ms(o)}`}</title></circle>)}
                {ref != null && <g><line x1={x(ref)} x2={x(ref)} y1={cy - 24} y2={cy + 24} stroke={INK} strokeWidth="1.5" strokeDasharray="4 3" /><text x={x(ref) + 4} y={cy - 26} fontSize="9.5" fill={INK}>reference ~{ref.toLocaleString()} ms</text></g>}
                <text x={BM.l - 10} y={cy + 17} textAnchor="end" fontSize="9" fill={MUTED}>median {ms(b.median)}</text>
                <text x={BM.l - 10} y={cy + 28} textAnchor="end" fontSize="9" fill={MUTED}>p95 {ms(ev.perEngine[e].latency.p95)} · n={b.n}</text>
              </g>
            );
          })}
        </svg>
      )}
      {rows.length > 0 && <details className="mt-1 text-xs"><summary className="cursor-pointer text-neutral-600">Values as a table</summary>
        <table className="mt-1 w-full text-left tabular-nums"><thead><tr className="text-neutral-500"><th className="font-medium">Engine</th>{["n", "min", "q1", "median", "q3", "max", "mean", "p95"].map((h) => <th key={h} className="text-right font-medium">{h}</th>)}</tr></thead>
          <tbody>{rows.map((e) => { const b = ev.perEngine[e].latency.box!; return <tr key={e} className="border-t border-neutral-100"><th className="font-normal"><EngineMark engine={e} /> {ENGINE_LABEL[e].replace(" RAG", "")}</th><td className="text-right">{b.n}</td>{[b.min, b.q1, b.median, b.q3, b.max, ev.perEngine[e].latency.total.mean, ev.perEngine[e].latency.p95].map((v, i) => <td key={i} className="text-right">{ms(v)}</td>)}</tr>; })}</tbody></table></details>}
    </section>
  );
}
