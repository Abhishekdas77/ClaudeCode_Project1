import { useEffect, useMemo, useRef, useState } from "react";
import ForceGraph3D from "react-force-graph-3d";
import * as THREE from "three";
import type { ActiveState, GraphIndex } from "../graph/model";
import { SphereScene, type Hit } from "../graph/SphereScene";
import { SURFACE } from "../graph/palette";
import { layoutSphere, nodeRadii, type GroupBy } from "../graph/sphereLayout";
import type { Focus } from "../store/useGraphStore";

const EMPTY = { nodes: [], links: [] }; // the library only hosts the renderer/camera/controls; the graph is drawn by SphereScene
const IDLE_PAUSE_MS = 1500;
const CLICK_SLOP_PX = 5;

/** Minimal surface of the library's imperative API that is used here. */
interface FgApi {
  scene(): THREE.Scene;
  camera(): THREE.Camera;
  renderer(): THREE.WebGLRenderer;
  controls(): (THREE.EventDispatcher & { autoRotate: boolean; autoRotateSpeed: number; enableDamping: boolean; minDistance: number; maxDistance: number }) | undefined;
  cameraPosition(pos: { x: number; y: number; z: number }, lookAt?: { x: number; y: number; z: number }, ms?: number): void;
  pauseAnimation(): void;
  resumeAnimation(): void;
}

export interface FlyTo {
  id: string;
  nonce: number;
}

interface Props {
  index: GraphIndex;
  groupBy: GroupBy;
  active: ActiveState;
  focus: Focus;
  matches: ReadonlySet<number>;
  autoRotate: boolean;
  flyTo: FlyTo | null;
  onNodeClick: (id: string) => void;
  onEdgeClick: (id: string) => void;
}

type Tip = { x: number; y: number; title: string; sub: string } | null;

/** The 3D canvas. Layout, colours and picking live in `graph/`; this component only wires them to React and the DOM. */
export function SphereGraph({ index, groupBy, active, focus, matches, autoRotate, flyTo, onNodeClick, onEdgeClick }: Props) {
  const box = useRef<HTMLDivElement>(null);
  const fg = useRef<FgApi | null>(null);
  const scene = useRef<SphereScene | null>(null);
  const [size, setSize] = useState({ w: 800, h: 600 });
  const [tip, setTip] = useState<Tip>(null);
  const [ready, setReady] = useState(false);
  const hover = useRef<Hit | null>(null);
  const idleTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const autoRotateOn = useRef(autoRotate);
  const resumeRotate = useRef<ReturnType<typeof setTimeout> | null>(null);

  const layout = useMemo(() => layoutSphere(index.nodes, groupBy), [index, groupBy]);
  const radii = useMemo(() => nodeRadii(index.nodes, layout.spacing, layout.radius * 0.045), [index, layout]);

  // Latest props for the DOM listeners (registered once).
  const latest = useRef({ index, active, focus, matches, onNodeClick, onEdgeClick });
  latest.current = { index, active, focus, matches, onNodeClick, onEdgeClick };

  const wake = () => {
    const api = fg.current;
    if (!api) return;
    api.resumeAnimation();
    if (idleTimer.current) clearTimeout(idleTimer.current);
    if (!autoRotateOn.current) idleTimer.current = setTimeout(() => fg.current?.pauseAnimation(), IDLE_PAUSE_MS);
  };

  const pushView = () => {
    const { index: ix, active: a, focus: f, matches: m } = latest.current;
    const h = hover.current;
    scene.current?.setView({
      active: a,
      hoverNode: h?.kind === "node" ? h.index : -1,
      hoverEdge: h?.kind === "edge" ? h.index : -1,
      focusNode: f?.kind === "node" ? (ix.nodeIdx.get(f.id) ?? -1) : -1,
      focusEdge: f?.kind === "edge" ? (ix.linkIdx.get(f.id) ?? -1) : -1,
      matches: m,
    });
    wake();
  };

  // size
  useEffect(() => {
    const el = box.current!;
    const ro = new ResizeObserver(([e]) => e && setSize({ w: Math.max(200, Math.floor(e.contentRect.width)), h: Math.max(300, Math.floor(e.contentRect.height)) }));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // scene + DOM listeners (once the library has created its renderer)
  useEffect(() => {
    let raf = 0, cancelled = false, cleanup: (() => void) | undefined;
    const boot = () => {
      if (cancelled) return;
      const api = fg.current;
      let canvas: HTMLCanvasElement | undefined;
      try {
        canvas = api?.renderer()?.domElement;
      } catch {
        canvas = undefined;
      }
      if (!api || !canvas) return void (raf = requestAnimationFrame(boot));

      const s = new SphereScene({ scene: () => api.scene(), camera: () => api.camera(), renderer: () => api.renderer() });
      scene.current = s;
      if (import.meta.env.DEV) (window as unknown as { __sphereScene?: SphereScene }).__sphereScene = s; // used by the performance checks
      const ctl = api.controls();
      if (ctl) {
        ctl.autoRotateSpeed = 0.5; // slow (about 3 degrees per second at 60 fps)
        ctl.enableDamping = true;
        ctl.autoRotate = autoRotateOn.current;
        // Stop rotating while the user drives the camera; resume a few seconds after they let go.
        ctl.addEventListener("start" as never, () => { ctl.autoRotate = false; if (resumeRotate.current) clearTimeout(resumeRotate.current); wake(); });
        ctl.addEventListener("end" as never, () => { resumeRotate.current = setTimeout(() => { ctl.autoRotate = autoRotateOn.current; wake(); }, 4000); });
      }

      let down: { x: number; y: number } | null = null, pending = false, last = { x: 0, y: 0 };
      let hoverAt: { x: number; y: number } | null = null; // pointer position the current hover was picked at
      const setHover = (hit: Hit | null) => {
        const prev = hover.current;
        if (prev?.kind === hit?.kind && prev?.index === hit?.index) return;
        hover.current = hit;
        const ctl2 = api.controls();
        if (ctl2) ctl2.autoRotate = !hit && autoRotateOn.current; // a moving target is hard to click: hold still while hovering
        const { index: ix } = latest.current;
        if (!hit) setTip(null);
        else if (hit.kind === "node") {
          const n = ix.nodes[hit.index]!;
          setTip({ x: last.x, y: last.y, title: n.label, sub: `${n.type} · ${n.degree} relation${n.degree === 1 ? "" : "s"} · click to select` });
        } else {
          const l = ix.links[hit.index]!, a = ix.nodes[ix.src[hit.index]!], b = ix.nodes[ix.dst[hit.index]!];
          setTip({ x: last.x, y: last.y, title: l.predicate.replace(/_/g, " "), sub: `${a?.label ?? l.source} → ${b?.label ?? l.target} · click to select` });
        }
        canvas!.style.cursor = hit ? "pointer" : "grab";
        pushView();
      };
      const onMove = (e: PointerEvent) => {
        const r = canvas!.getBoundingClientRect();
        last = { x: e.clientX - r.left, y: e.clientY - r.top };
        wake();
        if (e.buttons) return; // dragging the camera
        if (pending) return;
        pending = true;
        requestAnimationFrame(() => {
          pending = false;
          const hit = s.pick(e.clientX, e.clientY);
          hoverAt = { x: e.clientX, y: e.clientY };
          setHover(hit);
          setTip((t) => (t && hover.current ? { ...t, x: last.x, y: last.y } : t));
        });
      };
      const onDown = (e: PointerEvent) => { down = { x: e.clientX, y: e.clientY }; setTip(null); wake(); };
      const onUp = (e: PointerEvent) => {
        if (!down || e.button !== 0) return;
        const moved = Math.hypot(e.clientX - down.x, e.clientY - down.y);
        down = null;
        if (moved > CLICK_SLOP_PX) return; // an orbit drag, not a click
        // A click selects exactly what the tooltip showed: re-picking can choose a different one of several
        // near-parallel edges a pixel away (the pointer position can differ by sub-pixel rounding).
        const reuse = hover.current && hoverAt && Math.hypot(e.clientX - hoverAt.x, e.clientY - hoverAt.y) <= 3;
        const hit = reuse ? hover.current : s.pick(e.clientX, e.clientY);
        if (!hit) return;
        const { index: ix, onNodeClick: nc, onEdgeClick: ec } = latest.current;
        if (hit.kind === "node") nc(ix.nodes[hit.index]!.id);
        else ec(ix.links[hit.index]!.id);
      };
      const onLeave = () => setHover(null);
      const onWheel = () => wake();
      canvas.addEventListener("pointermove", onMove);
      canvas.addEventListener("pointerdown", onDown);
      canvas.addEventListener("pointerup", onUp);
      canvas.addEventListener("pointerleave", onLeave);
      canvas.addEventListener("wheel", onWheel, { passive: true });
      canvas.style.cursor = "grab";
      setReady(true);
      cleanup = () => {
        canvas!.removeEventListener("pointermove", onMove);
        canvas!.removeEventListener("pointerdown", onDown);
        canvas!.removeEventListener("pointerup", onUp);
        canvas!.removeEventListener("pointerleave", onLeave);
        canvas!.removeEventListener("wheel", onWheel);
      };
    };
    boot();
    return () => {
      cancelled = true;
      cancelAnimationFrame(raf);
      cleanup?.();
      if (idleTimer.current) clearTimeout(idleTimer.current);
      if (resumeRotate.current) clearTimeout(resumeRotate.current);
      scene.current?.dispose();
      scene.current = null;
      setReady(false);
    };
  }, []);

  // geometry for a new graph / grouping
  useEffect(() => {
    if (!ready || !scene.current) return;
    scene.current.setData(index, layout, radii);
    hover.current = null;
    setTip(null);
    fg.current?.cameraPosition({ x: 0, y: layout.radius * 0.35, z: layout.radius * 2.7 }, { x: 0, y: 0, z: 0 }, 0);
    pushView();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ready, index, layout, radii]);

  // selection / focus / search changes
  useEffect(() => {
    if (ready) pushView();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ready, active, focus, matches]);

  useEffect(() => {
    autoRotateOn.current = autoRotate;
    const ctl = fg.current?.controls();
    if (ctl) ctl.autoRotate = autoRotate && !hover.current;
    wake();
  }, [autoRotate]);

  // fly the camera to a node (search result, relation click)
  useEffect(() => {
    if (!ready || !flyTo || !scene.current) return;
    const i = index.nodeIdx.get(flyTo.id);
    if (i === undefined) return;
    const p = scene.current.node3D(i).normalize().multiplyScalar(layout.radius * 2.3);
    fg.current?.cameraPosition({ x: p.x, y: p.y, z: p.z }, { x: 0, y: 0, z: 0 }, 900);
    wake();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [flyTo?.nonce]);

  return (
    <div ref={box} className="relative h-full w-full overflow-hidden bg-[#1a1a19]" role="img" aria-label={`3D knowledge graph with ${index.nodes.length} entities and ${index.links.length} relations. Use the search box and the details panel for keyboard access.`}>
      <ForceGraph3D
        ref={fg as never}
        graphData={EMPTY}
        width={size.w}
        height={size.h}
        backgroundColor={SURFACE}
        controlType="orbit"
        showNavInfo={false}
        enablePointerInteraction={false}
        enableNodeDrag={false}
        rendererConfig={{ antialias: true, powerPreference: "high-performance" }}
      />
      {tip && (
        <div className="pointer-events-none absolute z-10 max-w-xs rounded-md border border-neutral-700 bg-neutral-900/95 px-2.5 py-1.5 shadow-lg" style={{ left: Math.min(tip.x + 14, size.w - 260), top: Math.min(tip.y + 14, size.h - 56) }}>
          <p className="text-sm font-semibold text-neutral-50">{tip.title}</p>
          <p className="text-xs text-neutral-300">{tip.sub}</p>
        </div>
      )}
    </div>
  );
}
