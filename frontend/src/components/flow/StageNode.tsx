import { Handle, Position, type Node, type NodeProps } from "@xyflow/react";
import type { WorkflowNodeDef } from "../../api/responses";
import { formatMs } from "../../store/chatReducer";
import { useWorkflowStore } from "../../store/useWorkflowStore";
import type { NodeVisual } from "../../workflow/runState";
import { Switch } from "./Switch";

export interface StageData extends Record<string, unknown> {
  def: WorkflowNodeDef;
  enabled: boolean;
  visual: NodeVisual;
  runs: number;
  ms: number;
  expanded: boolean;
}
export type StageNodeType = Node<StageData, "stage">;

const KIND: Record<string, string> = { retrieval: "bg-sky-500", fusion: "bg-violet-500", rerank: "bg-amber-500", control: "bg-neutral-500", generation: "bg-emerald-500" };

const FRAME: Record<NodeVisual, string> = {
  idle: "border-neutral-300",
  running: "border-accent-600 node-running",
  done: "border-emerald-500",
  skipped: "border-neutral-400",
  error: "border-red-500",
};

/** One pipeline stage: label, live status with duration, I/O toggle and the on/off switch. */
export function StageNode({ data }: NodeProps<StageNodeType>) {
  const { def, enabled, visual, runs, ms, expanded } = data;
  const toggleNode = useWorkflowStore.getState().toggleNode;
  const toggleExpanded = useWorkflowStore.getState().toggleExpanded;
  const status =
    visual === "running" ? { text: "Running…", cls: "text-accent-700", icon: "●" }
    : visual === "done" ? { text: formatMs(ms), cls: "text-emerald-700", icon: "✓" }
    : visual === "skipped" ? { text: "Skipped (off)", cls: "text-neutral-500", icon: "–" }
    : visual === "error" ? { text: "Failed", cls: "text-red-700", icon: "✕" }
    : { text: enabled ? "Idle" : "Off", cls: "text-neutral-500", icon: "○" };
  return (
    <div
      aria-label={`${def.label}: ${enabled ? "on" : "off"}, ${status.text}`}
      className={"w-[196px] rounded-lg border-2 px-3 py-2 shadow-sm transition-colors " + FRAME[visual] + (enabled ? " bg-white" : " border-dashed bg-neutral-100 opacity-70")}
    >
      {(["l-in", "t-in", "r-in"] as const).map((id, i) => <Handle key={id} id={id} type="target" position={[Position.Left, Position.Top, Position.Right][i]!} className="!h-1.5 !w-1.5 !border-0 !bg-transparent" />)}
      {(["r-out", "b-out", "l-out"] as const).map((id, i) => <Handle key={id} id={id} type="source" position={[Position.Right, Position.Bottom, Position.Left][i]!} className="!h-1.5 !w-1.5 !border-0 !bg-transparent" />)}
      <Handle id="b-in" type="target" position={Position.Bottom} className="!h-1.5 !w-1.5 !border-0 !bg-transparent" />
      <div className="flex items-center justify-between gap-2">
        <p className="flex min-w-0 items-center gap-1.5 text-sm font-semibold text-neutral-900">
          <span aria-hidden className={`h-2 w-2 shrink-0 rounded-full ${KIND[def.kind] ?? "bg-neutral-400"}`} />
          <span className="truncate">{def.label}</span>
        </p>
        {runs > 1 && <span title={`Ran ${runs} times (extra hops)`} className="shrink-0 rounded-full bg-accent-50 px-1.5 text-[11px] font-semibold text-accent-700">×{runs}</span>}
      </div>
      <p className={`mt-1 flex items-center gap-1.5 text-xs font-medium ${status.cls}`}>
        <span aria-hidden>{status.icon}</span>
        {status.text}
        {visual === "done" && runs > 1 && <span className="font-normal text-neutral-500">total</span>}
      </p>
      <div className="mt-1.5 flex items-center justify-between">
        <button type="button" aria-expanded={expanded} onClick={(e) => { e.stopPropagation(); toggleExpanded(def.id); }}
          className="nodrag nopan rounded px-1.5 py-0.5 text-[11px] font-medium text-neutral-600 hover:bg-neutral-100">
          I/O {expanded ? "▴" : "▾"}
        </button>
        <Switch on={enabled} label={`${enabled ? "Turn off" : "Turn on"} ${def.label}`} onChange={() => toggleNode(def.id)} />
      </div>
    </div>
  );
}
