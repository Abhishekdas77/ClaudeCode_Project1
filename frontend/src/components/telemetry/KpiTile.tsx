import type { TileModel } from "../../telemetry/kpiModel";
import { Sparkline } from "./Sparkline";

/** One KPI: a measured number with its provenance and trend, or an explicit "No data yet" with the reason. */
export function KpiTile({ tile }: { tile: TileModel }) {
  return (
    <article aria-label={tile.title} className="flex min-h-[11rem] flex-col rounded-lg border border-neutral-200 bg-white p-4 shadow-sm">
      <div className="flex items-start justify-between gap-2">
        <h3 className="text-sm font-medium text-neutral-600">{tile.title}</h3>
        {tile.badge && <span title={tile.badge.title} className="shrink-0 rounded-full bg-amber-100 px-2 py-0.5 text-[11px] font-medium text-amber-900">{tile.badge.text}</span>}
      </div>
      {tile.state === "value" ? (
        <>
          <p className="mt-2 text-3xl font-semibold tabular-nums text-neutral-900">{tile.value}</p>
          <p className="mt-0.5 text-xs text-neutral-600">{tile.sub}</p>
          <div className="mt-3"><Sparkline values={tile.series} unit={tile.seriesUnit} label={tile.seriesLabel} /><p className="mt-1 text-[11px] text-neutral-400">{tile.seriesLabel}</p></div>
          {tile.source && <p className="mt-auto pt-2 text-[11px] text-neutral-400">{tile.source}</p>}
        </>
      ) : (
        <div className="flex flex-1 flex-col justify-center">
          <p className="text-lg font-semibold text-neutral-400">{tile.state === "na" ? "Not applicable" : "No data yet"}</p>
          <p className="mt-1 text-xs text-neutral-500">{tile.reason}</p>
        </div>
      )}
    </article>
  );
}
