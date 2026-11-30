import type { GraphIndex } from "../graph/model";
import { typeColor } from "../graph/palette";
import { useEntityDetail, type EdgeDetail, type NodeDetail } from "../hooks/useEntityDetail";
import { useChatStore } from "../store/useChatStore";
import { useGraphStore } from "../store/useGraphStore";

type Chunk = NodeDetail["evidence"][number];

function Evidence({ items, total }: { items: Chunk[]; total: number }) {
  const open = useChatStore((s) => s.openCitation);
  return (
    <section aria-label="Evidence chunks" className="mt-4">
      <h4 className="text-xs font-semibold uppercase tracking-wide text-neutral-500">Evidence chunks ({total})</h4>
      {items.length === 0 && <p className="mt-1.5 text-sm text-neutral-500">No evidence chunk is recorded for this item.</p>}
      <ul className="mt-1.5 space-y-2">
        {items.map((c) => (
          <li key={c.chunk_id} className="rounded-md border border-neutral-200 bg-neutral-50 p-2.5">
            <p className="break-words text-xs font-medium text-neutral-800">{c.filename ?? c.doc_id} · {c.page != null ? `p.${c.page}` : "page n/a"}{c.section ? ` · §${c.section}` : ""}</p>
            <p className="mt-1 line-clamp-3 text-xs text-neutral-600">{c.snippet}</p>
            <button type="button" onClick={() => open({ chunkId: c.chunk_id, doc: c.doc_id, page: c.page ?? null, section: c.section ?? null, tag: `[${c.doc_id} · p.${c.page ?? "n/a"} · §${c.section ?? "n/a"}]` })} className="mt-1.5 text-xs font-medium text-accent-700 underline underline-offset-2">Open full passage</button>
          </li>
        ))}
      </ul>
      {total > items.length && <p className="mt-1.5 text-xs text-neutral-500">Showing the first {items.length} of {total}.</p>}
    </section>
  );
}

function Skeleton() {
  return <div role="status" aria-label="Loading details" className="mt-4 animate-pulse space-y-2.5">{[70, 100, 85, 100, 60].map((w, i) => <div key={i} className="h-3.5 rounded bg-neutral-200" style={{ width: `${w}%` }} />)}</div>;
}

/** Right-hand panel: details of the focused entity or relation, plus the current selection. */
export function EntityPanel({ index, onFocusNode }: { index: GraphIndex; onFocusNode: (id: string, fly: boolean) => void }) {
  const { focus, selNodes, selEdges, toggleNode, toggleEdge, setFocus } = useGraphStore();
  const d = useEntityDetail(focus);
  const label = (id: string) => index.nodes[index.nodeIdx.get(id) ?? -1]?.label ?? id;

  return (
    <aside aria-label="Details" className="flex min-h-0 flex-col overflow-y-auto rounded-lg border border-neutral-200 bg-white p-4 shadow-sm">
      {!focus && (
        <div className="py-6 text-center">
          <p className="text-sm font-medium text-neutral-800">Nothing selected for inspection</p>
          <p className="mt-1 text-sm text-neutral-500">Click a node or an edge in the graph, or search for an entity, to see its aliases, relations and evidence chunks here.</p>
        </div>
      )}

      {focus && (
        <div>
          <div className="flex items-start justify-between gap-2">
            <p className="text-xs font-semibold uppercase tracking-wide text-neutral-500">{focus.kind === "node" ? "Entity" : "Relation"}</p>
            <button type="button" onClick={() => setFocus(null)} aria-label="Close details" className="rounded p-0.5 text-neutral-400 hover:bg-neutral-100 hover:text-neutral-700">✕</button>
          </div>
          {d.state === "loading" && <Skeleton />}
          {d.state === "error" && (
            <div role="alert" className="mt-3 rounded-md border border-red-200 bg-red-50 p-3 text-sm text-red-800">
              <p className="font-medium">{d.error.message}</p>
              {d.error.hint && <p className="mt-0.5 text-red-700">{d.error.hint}</p>}
              <button type="button" onClick={d.retry} className="mt-2 rounded bg-red-600 px-2.5 py-1 text-xs font-medium text-white hover:bg-red-700">Retry</button>
            </div>
          )}

          {d.state === "ok" && d.detail.kind === "node" && (() => {
            const n = d.detail.data;
            const picked = selNodes.has(n.id);
            return (
              <>
                <h3 className="mt-1 break-words text-lg font-semibold text-neutral-900">{n.label}</h3>
                <p className="mt-0.5 flex items-center gap-2 text-sm text-neutral-600"><span aria-hidden className="h-2.5 w-2.5 rounded-full" style={{ background: typeColor(n.type) }} />{n.type}</p>
                <button type="button" onClick={() => toggleNode(n.id)} aria-pressed={picked} className={"mt-3 w-full rounded-md px-3 py-1.5 text-sm font-medium " + (picked ? "border border-neutral-300 text-neutral-700 hover:bg-neutral-50" : "bg-accent-600 text-white hover:bg-accent-700")}>
                  {picked ? "Deselect this entity" : "Select this entity"}
                </button>
                <dl className="mt-4 grid grid-cols-[auto_1fr] gap-x-4 gap-y-1.5 text-sm">
                  <dt className="text-neutral-500">Relations</dt><dd className="font-medium text-neutral-900">{n.degree}</dd>
                  <dt className="text-neutral-500">Practice areas</dt><dd className="font-medium text-neutral-900">{n.practice_areas.join(", ") || "n/a"}</dd>
                  <dt className="text-neutral-500">Documents</dt><dd className="break-words font-medium text-neutral-900">{n.doc_ids.join(", ") || "n/a"}</dd>
                </dl>
                <section aria-label="Aliases" className="mt-4">
                  <h4 className="text-xs font-semibold uppercase tracking-wide text-neutral-500">Aliases</h4>
                  {n.aliases.length ? <ul className="mt-1.5 flex flex-wrap gap-1.5">{n.aliases.map((a) => <li key={a} className="rounded-full bg-neutral-100 px-2.5 py-0.5 text-xs text-neutral-700">{a}</li>)}</ul> : <p className="mt-1 text-sm text-neutral-500">No aliases recorded.</p>}
                </section>
                <section aria-label="Relations" className="mt-4">
                  <h4 className="text-xs font-semibold uppercase tracking-wide text-neutral-500">Relations ({n.relations.length})</h4>
                  <ul className="mt-1.5 max-h-56 space-y-1 overflow-y-auto">
                    {n.relations.map((r) => (
                      <li key={r.edge_id} className="flex items-start gap-1.5 text-sm">
                        <span className="mt-0.5 shrink-0 rounded bg-neutral-100 px-1.5 py-0.5 font-mono text-[10px] text-neutral-600">{r.direction === "out" ? "→" : "←"} {r.predicate}</span>
                        <button type="button" onClick={() => onFocusNode(r.other.id, true)} className="min-w-0 break-words text-left text-accent-700 underline underline-offset-2">{r.other.label}</button>
                      </li>
                    ))}
                  </ul>
                </section>
                <Evidence items={n.evidence} total={n.evidence_total} />
              </>
            );
          })()}

          {d.state === "ok" && d.detail.kind === "edge" && (() => {
            const e: EdgeDetail = d.detail.data;
            const picked = selEdges.has(e.id);
            return (
              <>
                <h3 className="mt-1 text-lg font-semibold text-neutral-900">{e.predicate.replace(/_/g, " ")}</h3>
                <p className="mt-1 text-sm text-neutral-700">
                  <button type="button" onClick={() => onFocusNode(e.source.id, true)} className="text-accent-700 underline underline-offset-2">{e.source.label}</button>
                  {" → "}
                  <button type="button" onClick={() => onFocusNode(e.target.id, true)} className="text-accent-700 underline underline-offset-2">{e.target.label}</button>
                </p>
                <button type="button" onClick={() => toggleEdge(e.id)} aria-pressed={picked} className={"mt-3 w-full rounded-md px-3 py-1.5 text-sm font-medium " + (picked ? "border border-neutral-300 text-neutral-700 hover:bg-neutral-50" : "bg-accent-600 text-white hover:bg-accent-700")}>
                  {picked ? "Deselect this relation" : "Select this relation"}
                </button>
                <p className="mt-2 text-xs text-neutral-500">Selecting a relation limits Graph RAG to exactly the selected relations.</p>
                <dl className="mt-4 grid grid-cols-[auto_1fr] gap-x-4 gap-y-1.5 text-sm">
                  <dt className="text-neutral-500">Confidence</dt><dd className="font-medium text-neutral-900">{e.confidence}</dd>
                  <dt className="text-neutral-500">Source type</dt><dd className="font-medium text-neutral-900">{e.source.type}</dd>
                  <dt className="text-neutral-500">Target type</dt><dd className="font-medium text-neutral-900">{e.target.type}</dd>
                </dl>
                <Evidence items={e.evidence} total={e.evidence_total} />
              </>
            );
          })()}
        </div>
      )}

      <section aria-label="Current selection" className="mt-6 border-t border-neutral-200 pt-3">
        <h4 className="text-xs font-semibold uppercase tracking-wide text-neutral-500">Selection ({selNodes.size} nodes, {selEdges.size} edges)</h4>
        {selNodes.size + selEdges.size === 0 && <p className="mt-1 text-sm text-neutral-500">Empty: nothing restricts retrieval.</p>}
        <ul className="mt-1.5 flex flex-wrap gap-1.5">
          {[...selNodes].slice(0, 60).map((id) => (
            <li key={id} className="flex items-center gap-1 rounded-full bg-neutral-100 py-0.5 pl-2.5 pr-1 text-xs text-neutral-800">
              <button type="button" onClick={() => onFocusNode(id, true)} className="max-w-40 truncate hover:underline" title={label(id)}>{label(id)}</button>
              <button type="button" onClick={() => toggleNode(id)} aria-label={`Remove ${label(id)} from the selection`} className="rounded-full px-1 text-neutral-500 hover:bg-neutral-200">✕</button>
            </li>
          ))}
          {[...selEdges].slice(0, 40).map((id) => {
            const l = index.links[index.linkIdx.get(id) ?? -1];
            const text = l ? `${l.predicate.replace(/_/g, " ")}: ${label(l.source)} → ${label(l.target)}` : id;
            return (
              <li key={id} className="flex items-center gap-1 rounded-full bg-accent-50 py-0.5 pl-2.5 pr-1 text-xs text-accent-700">
                <button type="button" onClick={() => setFocus({ kind: "edge", id })} className="max-w-48 truncate hover:underline" title={text}>{text}</button>
                <button type="button" onClick={() => toggleEdge(id)} aria-label={`Remove relation ${text} from the selection`} className="rounded-full px-1 hover:bg-accent-100">✕</button>
              </li>
            );
          })}
        </ul>
        {selNodes.size > 60 && <p className="mt-1.5 text-xs text-neutral-500">Showing 60 of {selNodes.size} selected nodes.</p>}
      </section>
    </aside>
  );
}
