import { formatMs } from "../../store/chatReducer";
import { sparkline } from "../../telemetry/sparkline";

const W = 132, H = 36;
const LINE = "#2a78d6"; // categorical slot 1 (single series)

/** Trend of the last N measured values. Missing values are gaps; fewer than 2 points is said, not drawn as a line. */
export function Sparkline({ values, unit, label }: { values: (number | null)[]; unit: "ratio" | "ms"; label: string }) {
  const g = sparkline(values, W, H);
  const fmt = (v: number) => (unit === "ms" ? formatMs(v) : `${(v * 100).toFixed(0)}%`);
  if (g.n === 0) return <p className="text-xs text-neutral-400">No trend yet</p>;
  const lastVal = [...values].reverse().find((v): v is number => v !== null)!;
  const text = `${label}: ${g.n} point${g.n === 1 ? "" : "s"}, from ${fmt(g.min!)} to ${fmt(g.max!)}, latest ${fmt(lastVal)}`;
  return (
    <div className="flex items-center gap-2">
      <svg role="img" aria-label={text} viewBox={`0 0 ${W} ${H}`} width={W} height={H} className="shrink-0 overflow-visible">
        <title>{text}</title>
        <line x1="0" x2={W} y1={H - 0.5} y2={H - 0.5} stroke="#e5e5e5" strokeWidth="1" />
        {g.paths.map((d, i) => <path key={i} d={d} fill="none" stroke={LINE} strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" />)}
        {g.dots.map((p, i) => <circle key={i} cx={p.x} cy={p.y} r="2" fill={LINE} />)}
        {g.last && <circle cx={g.last.x} cy={g.last.y} r="3" fill={LINE} stroke="#fff" strokeWidth="1.5" />}
      </svg>
      <span className="text-[11px] leading-tight text-neutral-500">{g.n === 1 ? "1 point" : <>{fmt(g.min!)}<br />–&nbsp;{fmt(g.max!)}</>}</span>
    </div>
  );
}
