import { BaseEdge, EdgeLabelRenderer, getBezierPath, type Edge, type EdgeProps } from "@xyflow/react";
import { useWorkflowStore } from "../../store/useWorkflowStore";
import { Switch } from "./Switch";

export interface EdgeData extends Record<string, unknown> {
  id: string;
  toggleable: boolean;
  conditional: boolean;
  back: boolean;
  enabled: boolean;
  /** an endpoint node is switched off, so nothing flows even though the edge itself is on */
  bypassed: boolean;
  taken: number;
  running: boolean;
}
export type ToggleEdgeType = Edge<EdgeData, "toggle">;

/** An edge with its own on/off switch at the midpoint (or a lock when the backend cannot cut it). */
export function ToggleEdge({ sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition, data, markerEnd }: EdgeProps<ToggleEdgeType>) {
  const d = data!;
  const [path, labelX, labelY] = getBezierPath({ sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition, curvature: d.back ? 0.6 : 0.25 });
  const off = !d.enabled, grey = off || d.bypassed;
  const stroke = grey ? "#a3a3a3" : d.taken ? "#d04a02" : "#737373";
  const toggleEdge = useWorkflowStore.getState().toggleEdge;
  return (
    <>
      <BaseEdge path={path} markerEnd={markerEnd}
        className={d.running && !grey ? "edge-flow" : undefined}
        style={{ stroke, strokeWidth: d.taken && !grey ? 2.75 : 1.75, strokeDasharray: grey ? "6 5" : d.conditional && !d.taken ? "2 4" : undefined, opacity: grey ? 0.75 : 1 }} />
      <EdgeLabelRenderer>
        <div style={{ transform: `translate(-50%, -50%) translate(${labelX}px, ${labelY}px)` }} className="nodrag nopan pointer-events-auto absolute flex items-center gap-1 rounded-full border border-neutral-200 bg-white/95 px-1.5 py-0.5 text-[10px] shadow-sm">
          {d.conditional && <span className="font-medium text-neutral-600">{d.back ? "next hop" : "if"}</span>}
          {d.taken > 1 && <span className="font-semibold text-accent-700">×{d.taken}</span>}
          {d.toggleable
            ? <Switch on={d.enabled} label={`${d.enabled ? "Cut" : "Restore"} relation ${d.id}`} onChange={() => toggleEdge(d.id)} />
            : <span role="img" aria-label={`Relation ${d.id} cannot be cut; switch off its nodes instead`} title="This relation cannot be cut. Switch off one of its nodes instead." className="cursor-help text-neutral-400">
              <svg aria-hidden viewBox="0 0 16 16" className="h-3.5 w-3.5" fill="currentColor"><path d="M8 1a3.5 3.5 0 0 0-3.5 3.5V6H4a1 1 0 0 0-1 1v6a1 1 0 0 0 1 1h8a1 1 0 0 0 1-1V7a1 1 0 0 0-1-1h-.5V4.5A3.5 3.5 0 0 0 8 1Zm-2 3.5a2 2 0 1 1 4 0V6H6V4.5Z" /></svg>
            </span>}
        </div>
      </EdgeLabelRenderer>
    </>
  );
}
