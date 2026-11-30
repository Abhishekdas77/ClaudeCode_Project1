import { useId, useMemo, useState } from "react";
import type { PracticeArea } from "../api/client";
import { searchNodes, type ActiveState, type GraphIndex } from "../graph/model";
import { typeColor } from "../graph/palette";
import type { GroupBy } from "../graph/sphereLayout";
import { PRACTICE_AREAS } from "../store/useAppStore";
import { useGraphStore, type AreaFilter } from "../store/useGraphStore";

const btn = "rounded-md border border-neutral-300 bg-white px-3 py-1.5 text-sm font-medium text-neutral-800 hover:bg-neutral-50 disabled:cursor-not-allowed disabled:opacity-40";

/** Search box with a keyboard-operable result list (combobox pattern). */
function Search({ index, onPick }: { index: GraphIndex; onPick: (id: string) => void }) {
  const { query, setQuery } = useGraphStore();
  const [cursor, setCursor] = useState(0);
  const [open, setOpen] = useState(false);
  const id = useId();
  const hits = useMemo(() => searchNodes(index.nodes, query, 8), [index, query]);
  const pick = (i: number) => { const n = index.nodes[hits[i] ?? -1]; if (n) { onPick(n.id); setOpen(false); } };
  return (
    <div className="relative w-64">
      <label htmlFor={id} className="sr-only">Search entities by name or alias</label>
      <input
        id={id} role="combobox" aria-expanded={open && hits.length > 0} aria-controls={`${id}-list`} aria-autocomplete="list" autoComplete="off"
        value={query} placeholder="Search entities or aliases…"
        onChange={(e) => { setQuery(e.target.value); setCursor(0); setOpen(true); }}
        onFocus={() => setOpen(true)} onBlur={() => setTimeout(() => setOpen(false), 120)}
        onKeyDown={(e) => {
          if (e.key === "ArrowDown") { e.preventDefault(); setCursor((c) => Math.min(c + 1, hits.length - 1)); setOpen(true); }
          else if (e.key === "ArrowUp") { e.preventDefault(); setCursor((c) => Math.max(c - 1, 0)); }
          else if (e.key === "Enter" && hits.length) { e.preventDefault(); pick(cursor); }
          else if (e.key === "Escape") { setQuery(""); setOpen(false); }
        }}
        className="w-full rounded-md border border-neutral-300 bg-white py-1.5 pl-3 pr-8 text-sm placeholder:text-neutral-400 focus:border-accent-600"
      />
      {query && <button type="button" aria-label="Clear search" onClick={() => setQuery("")} className="absolute right-1.5 top-1.5 rounded px-1 text-neutral-400 hover:text-neutral-700">✕</button>}
      {open && query.trim() && (
        <ul id={`${id}-list`} role="listbox" className="absolute z-30 mt-1 max-h-72 w-96 overflow-y-auto rounded-md border border-neutral-200 bg-white py-1 shadow-lg">
          {hits.length === 0 && <li className="px-3 py-2 text-sm text-neutral-500">No entity or alias matches “{query}”.</li>}
          {hits.map((h, i) => {
            const n = index.nodes[h]!;
            return (
              <li key={n.id} role="option" aria-selected={i === cursor} onMouseDown={(e) => { e.preventDefault(); pick(i); }} onMouseEnter={() => setCursor(i)}
                className={"flex cursor-pointer items-center gap-2 px-3 py-1.5 text-sm " + (i === cursor ? "bg-accent-50" : "")}>
                <span aria-hidden className="h-2.5 w-2.5 shrink-0 rounded-full" style={{ background: typeColor(n.type) }} />
                <span className="min-w-0 flex-1 truncate">{n.label}</span>
                <span className="shrink-0 text-xs text-neutral-500">{n.type}</span>
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}

export function GraphToolbar({ index, active, onPick }: { index: GraphIndex; active: ActiveState; onPick: (id: string) => void }) {
  const g = useGraphStore();
  const seeds = g.selNodes.size > 0 || g.focus?.kind === "node";
  // Sync state is always reported, also for an EMPTY selection: a failed "clear" leaves the server restricted.
  const syncError = g.sync.state === "error";
  const syncText = syncError ? "Not applied"
    : g.sync.state === "saving" ? (active.restricting ? "Applying to Graph RAG…" : "Clearing the restriction…")
    : !active.restricting ? "No selection: retrieval is unrestricted"
    : !g.applyToRetrieval ? "Selection is for viewing only"
    : "Applied to Graph RAG ✓";
  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-2.5 rounded-lg border border-neutral-200 bg-white p-3 shadow-sm">
      <Search index={index} onPick={onPick} />
      <label className="flex items-center gap-2 text-sm text-neutral-600">
        Practice area
        <select value={g.area} onChange={(e) => g.setArea(e.target.value as AreaFilter)} className="rounded-md border border-neutral-300 bg-white px-2 py-1.5 text-sm text-neutral-900">
          <option value="all">All areas</option>
          {PRACTICE_AREAS.map((a) => <option key={a.value} value={a.value satisfies PracticeArea}>{a.label}</option>)}
        </select>
      </label>
      <label className="flex items-center gap-2 text-sm text-neutral-600">
        Group by
        <select value={g.groupBy} onChange={(e) => g.setGroupBy(e.target.value as GroupBy)} className="rounded-md border border-neutral-300 bg-white px-2 py-1.5 text-sm text-neutral-900">
          <option value="type">Entity type</option>
          <option value="community">Community</option>
        </select>
      </label>
      <label className="flex items-center gap-2 text-sm text-neutral-600">
        <input type="checkbox" checked={g.autoRotate} onChange={(e) => g.setAutoRotate(e.target.checked)} /> Auto-rotate
      </label>

      <div className="flex flex-wrap items-center gap-2 border-l border-neutral-200 pl-4">
        <button type="button" className={btn} onClick={g.selectAll} disabled={index.nodes.length === 0}>Select all</button>
        <button type="button" className={btn} onClick={g.clearSelection} disabled={!active.restricting}>Clear</button>
        <span className="inline-flex items-center gap-1.5">
          <button type="button" className={btn} onClick={g.selectNeighbourhood} disabled={!seeds} title={seeds ? "Select the selected (or opened) entities and everything within k hops" : "Select or open an entity first"}>
            Select neighbourhood
          </button>
          <label className="flex items-center gap-1 text-sm text-neutral-600">
            <input type="number" min={1} max={6} value={g.hops} onChange={(e) => g.setHops(Number(e.target.value))} aria-label="Neighbourhood size in hops" className="w-14 rounded-md border border-neutral-300 px-2 py-1.5 text-sm text-neutral-900" />
            hops
          </label>
        </span>
      </div>

      <div className="ml-auto flex flex-col items-end">
        <p role="status" aria-live="polite" className="text-sm font-semibold text-neutral-900">
          <span className="tabular-nums">{active.activeNodes.toLocaleString()}</span> nodes / <span className="tabular-nums">{active.activeEdges.toLocaleString()}</span> edges active
        </p>
        <p className={"text-xs " + (syncError ? "font-medium text-red-600" : "text-neutral-500")}>
          {syncText}
          {g.sync.state === "error" && (<> · {g.sync.error.message} <button type="button" onClick={g.retrySync} className="underline">Retry</button></>)}
          {active.hiddenSelected.nodes + active.hiddenSelected.edges > 0 && ` · ${active.hiddenSelected.nodes + active.hiddenSelected.edges} selected item(s) hidden by the view filter`}
        </p>
      </div>
    </div>
  );
}
