import { ENGINE_COLOR, ENGINE_MARK } from "../../benchmark/charts";
import { ENGINE_LABEL } from "../../benchmark/evaluation";
import type { EngineId } from "../../benchmark/types";

/** Engine marker: colour AND shape, so identity never depends on colour alone. */
export function EngineMark({ engine, size = 10 }: { engine: EngineId; size?: number }) {
  const c = ENGINE_COLOR[engine], s = size, h = s / 2;
  return (
    <svg aria-hidden width={s} height={s} viewBox={`0 0 ${s} ${s}`} className="inline-block shrink-0">
      {ENGINE_MARK[engine] === "circle" ? <circle cx={h} cy={h} r={h - 0.5} fill={c} /> : ENGINE_MARK[engine] === "square" ? <rect x="0.5" y="0.5" width={s - 1} height={s - 1} rx="1" fill={c} /> : <path d={`M${h} 0.5 L${s - 0.5} ${h} L${h} ${s - 0.5} L0.5 ${h} Z`} fill={c} />}
    </svg>
  );
}
export const EngineName = ({ engine }: { engine: EngineId }) => <span className="inline-flex items-center gap-1.5"><EngineMark engine={engine} />{ENGINE_LABEL[engine]}</span>;

export function Badge({ children, tone = "neutral", title }: { children: React.ReactNode; tone?: "neutral" | "warn" | "good" | "bad" | "accent"; title?: string }) {
  const cls = { neutral: "bg-neutral-100 text-neutral-700", warn: "bg-amber-100 text-amber-900", good: "bg-emerald-50 text-emerald-800", bad: "bg-red-50 text-red-800", accent: "bg-accent-50 text-accent-700" }[tone];
  return <span title={title} className={`inline-flex items-center rounded-full px-2 py-0.5 text-[11px] font-medium ${cls}`}>{children}</span>;
}
