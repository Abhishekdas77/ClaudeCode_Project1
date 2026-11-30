import type { Engine } from "../../api/client";
import { formatMs } from "../../store/chatReducer";
import { ENGINES } from "../../store/useAppStore";
import type { LatencyBar } from "../../telemetry/kpiModel";

// Validated categorical slots 1-3 (light surface, fixed order) + a neutral for the un-attributed remainder.
const COLOR: Record<string, string> = { retrieval_ms: "#2a78d6", graph_traversal_ms: "#eb6834", llm_ms: "#1baf7a", other_ms: "#a3a3a3" };
const LABEL: Record<string, string> = { retrieval_ms: "Retrieval", graph_traversal_ms: "Graph traversal", llm_ms: "LLM inference", other_ms: "Other (not attributed)" };

/** Mean latency per engine as a stacked bar: retrieval / graph traversal / LLM inference (+ the remainder), with a table. */
export function LatencyBreakdown({ bars, selected }: { bars: LatencyBar[]; selected: Engine }) {
  const scale = Math.max(1, ...bars.map((b) => b.segments.reduce((a, s) => a + s.ms, 0)));
  const keys = ["retrieval_ms", "graph_traversal_ms", "llm_ms", "other_ms"] as const;
  return (
    <section aria-label="Latency breakdown" className="rounded-lg border border-neutral-200 bg-white p-4 shadow-sm">
      <h3 className="text-sm font-semibold text-neutral-900">Latency breakdown <span className="font-normal text-neutral-500">· mean per chat query</span></h3>
      {bars.length === 0 ? (
        <div className="py-6 text-center"><p className="text-lg font-semibold text-neutral-400">No data yet</p><p className="mt-1 text-xs text-neutral-500">Ask a question in the chat tab: every engine you use appears here with its measured retrieval, graph traversal and LLM time.</p></div>
      ) : (
        <>
          <ul className="mt-3 flex flex-wrap gap-x-5 gap-y-1 text-xs text-neutral-700" aria-label="Legend">
            {keys.map((k) => <li key={k} className="flex items-center gap-1.5"><span aria-hidden className="h-2.5 w-2.5 rounded-sm" style={{ background: COLOR[k] }} />{LABEL[k]}</li>)}
          </ul>
          <div className="mt-3 space-y-3">
            {bars.map((b) => {
              const sum = b.segments.reduce((a, s) => a + s.ms, 0);
              return (
                <div key={b.engine} className={"flex items-center gap-3 rounded-md px-2 py-1.5 " + (b.engine === selected ? "bg-neutral-50 ring-1 ring-neutral-200" : "")}>
                  <span className={"w-16 shrink-0 text-sm " + (b.engine === selected ? "font-semibold text-neutral-900" : "text-neutral-700")}>{ENGINES.find((e) => e.value === b.engine)?.label}</span>
                  <div className="flex h-7 flex-1" role="img" aria-label={b.segments.map((s) => `${LABEL[s.key]} ${formatMs(s.ms)}`).join(", ")}>
                    {b.segments.filter((s) => s.ms > 0).map((s) => {
                      const w = (s.ms / scale) * 100;
                      return (
                        <div key={s.key} title={`${LABEL[s.key]}: ${formatMs(s.ms)}`} className="flex min-w-px items-center justify-center overflow-hidden border-r-2 border-white text-[11px] font-medium text-white last:border-r-0 first:rounded-l last:rounded-r" style={{ width: `${w}%`, background: COLOR[s.key] }}>
                          {w >= 14 && <span className="truncate px-1" style={{ color: s.key === "other_ms" ? "#171717" : "#fff" }}>{formatMs(s.ms)}</span>}
                        </div>
                      );
                    })}
                  </div>
                  <span className="w-28 shrink-0 text-right text-xs tabular-nums text-neutral-600">{formatMs(sum)} <span className="text-neutral-400">· n={b.n}</span></span>
                </div>
              );
            })}
          </div>
          <table className="mt-4 w-full text-left text-xs">
            <caption className="sr-only">Mean latency per engine and bucket, in milliseconds</caption>
            <thead><tr className="border-b border-neutral-200 text-neutral-500"><th className="py-1 font-medium">Engine</th>{keys.map((k) => <th key={k} className="py-1 text-right font-medium">{(LABEL[k] ?? k).replace(" (not attributed)", "")}</th>)}<th className="py-1 text-right font-medium">Total (wall clock)</th><th className="py-1 text-right font-medium">Queries</th></tr></thead>
            <tbody>{bars.map((b) => (
              <tr key={b.engine} className="border-b border-neutral-100 tabular-nums">
                <th scope="row" className="py-1 font-normal text-neutral-800">{ENGINES.find((e) => e.value === b.engine)?.label}</th>
                {b.segments.map((s) => <td key={s.key} className="py-1 text-right">{formatMs(s.ms)}</td>)}
                <td className="py-1 text-right font-medium">{formatMs(b.total)}</td><td className="py-1 text-right text-neutral-500">{b.n}</td>
              </tr>))}</tbody>
          </table>
          <p className="mt-2 text-[11px] text-neutral-500">Means over live chat queries (cold model loads included). Retrieval, graph and vector branches can run in parallel, so the buckets may add up to more than the wall-clock total; “Other” is the time no bucket claimed.</p>
        </>
      )}
    </section>
  );
}
