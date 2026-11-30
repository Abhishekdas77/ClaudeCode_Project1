import "@xyflow/react/dist/style.css";
import { Background, Controls, MarkerType, ReactFlow, type Edge, type Node } from "@xyflow/react";
import { useMemo } from "react";
import type { EngineTopology } from "../../api/responses";
import { useWorkflowStore } from "../../store/useWorkflowStore";
import { layoutDag } from "../../workflow/layout";
import { nodeVisual, totalMs } from "../../workflow/runState";
import { StageNode, type StageNodeType } from "./StageNode";
import { ToggleEdge, type ToggleEdgeType } from "./ToggleEdge";

const nodeTypes = { stage: StageNode };
const edgeTypes = { toggle: ToggleEdge };

/** The engine's DAG as an interactive React Flow graph; colours and animation come from the live run trace. */
export function WorkflowCanvas({ topology }: { topology: EngineTopology }) {
  const toggles = useWorkflowStore((s) => s.toggles);
  const trace = useWorkflowStore((s) => s.trace);
  const expanded = useWorkflowStore((s) => s.expanded);
  const place = useMemo(() => layoutDag(topology), [topology]);

  const nodes = useMemo<Node[]>(
    () => topology.nodes.map((def) => {
      const runs = trace.nodeRuns[def.id];
      const data: StageNodeType["data"] = { def, enabled: toggles.nodes[def.id] ?? true, visual: nodeVisual(runs), runs: runs?.length ?? 0, ms: totalMs(runs), expanded: !!expanded[def.id] };
      return { id: def.id, type: "stage", position: place.positions.get(def.id)!, data, draggable: false, selectable: false } satisfies StageNodeType;
    }),
    [topology, toggles.nodes, trace.nodeRuns, expanded, place],
  );

  const edges = useMemo<Edge[]>(
    () => topology.edges.map((e) => {
      const enabled = toggles.edges[e.id] ?? true;
      const bypassed = !(toggles.nodes[e.source] ?? true) || !(toggles.nodes[e.target] ?? true);
      const taken = trace.edgeTaken[e.id] ?? 0;
      const h = place.handles.get(e.id)!;
      const grey = !enabled || bypassed;
      const data: ToggleEdgeType["data"] = { id: e.id, toggleable: e.toggleable, conditional: e.conditional, back: place.backEdges.has(e.id), enabled, bypassed, taken, running: nodeVisual(trace.nodeRuns[e.target]) === "running" && taken > 0 };
      return { id: e.id, source: e.source, target: e.target, sourceHandle: h.source, targetHandle: h.target, type: "toggle", data, selectable: false,
        markerEnd: { type: MarkerType.ArrowClosed, width: 16, height: 16, color: grey ? "#a3a3a3" : taken ? "#d04a02" : "#737373" } } satisfies ToggleEdgeType;
    }),
    [topology, toggles, trace, place],
  );

  return (
    <div className="h-[34rem] w-full rounded-lg border border-neutral-200 bg-neutral-50" role="group" aria-label={`${topology.engine} engine workflow`}>
      <ReactFlow key={topology.engine} nodes={nodes} edges={edges} nodeTypes={nodeTypes} edgeTypes={edgeTypes}
        fitView fitViewOptions={{ padding: 0.18 }} minZoom={0.4} maxZoom={1.6}
        nodesDraggable={false} nodesConnectable={false} elementsSelectable={false} zoomOnScroll={false} panOnScroll={false} proOptions={{ hideAttribution: false }}>
        <Background gap={20} color="#e5e5e5" />
        <Controls showInteractive={false} />
      </ReactFlow>
    </div>
  );
}
