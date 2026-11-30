import { useMemo } from "react";
import type { GraphIndex } from "../graph/model";
import { OTHER_COLOR, TYPE_SLOTS, typeRank } from "../graph/palette";
import type { GroupBy } from "../graph/sphereLayout";

/** Legend: entity type -> colour (with counts in the current view), plus what size, halo and dimming mean. */
export function GraphLegend({ index, groupBy }: { index: GraphIndex; groupBy: GroupBy }) {
  const rows = useMemo(() => {
    const c = new Map<string, number>();
    for (const n of index.nodes) c.set(n.type, (c.get(n.type) ?? 0) + 1);
    const known = TYPE_SLOTS.filter((s) => c.has(s.type)).map((s) => ({ label: s.type, color: s.color, n: c.get(s.type)! }));
    const other = [...c].filter(([t]) => typeRank(t) >= TYPE_SLOTS.length).reduce((a, [, n]) => a + n, 0);
    return other ? [...known, { label: "Other types", color: OTHER_COLOR, n: other }] : known;
  }, [index]);
  return (
    <div className="pointer-events-auto absolute bottom-3 left-3 z-10 w-56 rounded-md border border-neutral-700 bg-neutral-900/90 p-3 text-xs text-neutral-200 shadow-lg backdrop-blur">
      <p className="font-semibold uppercase tracking-wide text-neutral-400">Entity type</p>
      <ul className="mt-1.5 space-y-1">
        {rows.map((r) => (
          <li key={r.label} className="flex items-center justify-between gap-2">
            <span className="flex min-w-0 items-center gap-2"><span aria-hidden className="h-2.5 w-2.5 shrink-0 rounded-full" style={{ background: r.color }} /><span className="truncate">{r.label}</span></span>
            <span className="tabular-nums text-neutral-400">{r.n}</span>
          </li>
        ))}
      </ul>
      <div className="mt-2.5 space-y-1 border-t border-neutral-700 pt-2 text-neutral-400">
        <p><span aria-hidden className="mr-1.5 inline-block h-2 w-2 rounded-full bg-neutral-300" /><span aria-hidden className="mr-1.5 -ml-1 inline-block h-3 w-3 rounded-full bg-neutral-300" />Size = number of relations</p>
        <p><span aria-hidden className="mr-1.5 inline-block h-3 w-3 rounded-full border-2 border-white" />White ring = selected</p>
        <p><span aria-hidden className="mr-1.5 inline-block h-3 w-3 rounded-full border-2 border-accent-500" />Orange ring = open in panel</p>
        <p><span aria-hidden className="mr-1.5 inline-block h-3 w-3 rounded-full bg-neutral-700" />Dimmed = not active for retrieval</p>
        <p>Bands: {groupBy === "type" ? "one latitude band per entity type" : "one band per community"}</p>
      </div>
    </div>
  );
}
