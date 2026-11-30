import * as THREE from "three";
import SpriteText from "three-spritetext";
import type { ActiveState, GraphIndex } from "./model";
import { blendToSurface, hexToRgb, typeColor } from "./palette";
import type { SphereLayout } from "./sphereLayout";

/**
 * All graph geometry in THREE objects whose count does not grow with the graph:
 *   - one InstancedMesh for the nodes, one for their halos  -> 2 draw calls for any number of nodes
 *   - one LineSegments for every edge (per-vertex RGBA)      -> 1 draw call for any number of edges
 *   - a handful of text sprites for hovered / selected / searched items only
 * (react-force-graph's own node/link objects are one mesh / one line each, i.e. N + E draw calls, and it raycasts
 * all of them on every mouse move. Here picking projects node centres to the screen instead: O(N + E) arithmetic.)
 */
export interface SceneHost {
  scene(): THREE.Scene;
  camera(): THREE.Camera;
  renderer(): THREE.WebGLRenderer;
}

export interface Hit {
  kind: "node" | "edge";
  index: number;
}

export interface ViewState {
  active: ActiveState;
  hoverNode: number;
  hoverEdge: number;
  focusNode: number;
  focusEdge: number;
  /** nodes matching the search box */
  matches: ReadonlySet<number>;
}

export const NO_VIEW_INDEX = -1;
/** sRGB 0-255 -> the linear 0-1 values three.js buffers/instance colours hold (output is re-encoded to sRGB on screen). */
const linear = (r: number, g: number, b: number): [number, number, number] => {
  const c = new THREE.Color().setRGB(r / 255, g / 255, b / 255, THREE.SRGBColorSpace);
  return [c.r, c.g, c.b];
};
const EDGE_NEUTRAL = linear(...hexToRgb("#d8d7d0"));
const EDGE_SELECTED = linear(...hexToRgb("#eb8c00")); // accent
const EDGE_FOCUS = linear(255, 204, 77);
const HALO = {
  selected: new THREE.Color("#ffffff"),
  hover: new THREE.Color("#c9c8c0"),
  focus: new THREE.Color("#eb8c00"),
  match: new THREE.Color("#f2d16b"),
};
/** Selected / searched nodes that get a text label (the focused and hovered ones always do). More would be unreadable. */
const MAX_SELECTED_LABELS = 8;
const MAX_MATCH_LABELS = 12;
const MAX_EDGE_LABELS = 8;
const LABEL_MAX_CHARS = 30;
/** Node count up to which spheres get finer tessellation (few, large nodes show their polygons). */
const DETAILED_SPHERE_MAX_NODES = 600;
const PICK_NODE_MIN_PX = 6;
const PICK_EDGE_PX = 6;

export class SphereScene {
  private group = new THREE.Group();
  private nodes?: THREE.InstancedMesh;
  private halos?: THREE.InstancedMesh;
  private lines?: THREE.LineSegments;
  private labels = new THREE.Group();
  private ix?: GraphIndex;
  private pos: Float32Array = new Float32Array(0);
  private radii: Float32Array = new Float32Array(0);
  private baseColor: THREE.Color[] = [];
  private dimColor: THREE.Color[] = [];
  private spacing = 10;
  private textHeight = 3;
  private lastView?: ViewState;
  private sx = new Float32Array(0);
  private sy = new Float32Array(0);
  private sz = new Float32Array(0);
  private sr = new Float32Array(0);
  private sv = new Uint8Array(0);

  constructor(private host: SceneHost) {
    this.group.name = "sphere-graph";
    this.labels.name = "sphere-graph-labels";
    host.scene().add(this.group, this.labels);
  }

  get drawCalls(): number {
    return this.host.renderer().info.render.calls;
  }

  /** Build all geometry for a (new) graph. Positions are fixed: nothing here ever moves. */
  setData(ix: GraphIndex, layout: SphereLayout, radii: Float32Array): void {
    this.clearMeshes();
    this.ix = ix;
    this.pos = layout.positions;
    this.radii = radii;
    this.spacing = layout.spacing;
    // ~12 px of text at the default camera distance (2.7 radii, 50 degree fov), whatever the graph size.
    this.textHeight = Math.max(2, layout.radius * 0.045);
    const n = ix.nodes.length, e = ix.links.length;
    this.baseColor = ix.nodes.map((d) => new THREE.Color(typeColor(d.type)));
    this.dimColor = ix.nodes.map((d) => new THREE.Color().setRGB(...(blendToSurface(typeColor(d.type), 0.2).map((v) => v / 255) as [number, number, number]), THREE.SRGBColorSpace));
    this.sx = new Float32Array(n); this.sy = new Float32Array(n); this.sz = new Float32Array(n);
    this.sr = new Float32Array(n); this.sv = new Uint8Array(n);

    const detailed = n <= DETAILED_SPHERE_MAX_NODES; // 16x12 (~340 triangles) for small graphs, 8x6 (~80) for thousands
    const sphere = new THREE.SphereGeometry(1, detailed ? 16 : 8, detailed ? 12 : 6);
    this.nodes = // Unlit on purpose: the host scene adds ambient + directional lights that would brighten the validated hex colours
    // by up to ~1.6x, so rendered colours would no longer match the legend (and "dimmed" nodes would not look dimmed).
    new THREE.InstancedMesh(sphere, new THREE.MeshBasicMaterial(), Math.max(n, 1));
    this.nodes.count = n;
    this.nodes.frustumCulled = false; // the instance bounds are not tracked; the whole graph is always on screen
    this.halos = new THREE.InstancedMesh(
      new THREE.SphereGeometry(1, detailed ? 16 : 8, detailed ? 12 : 6),
      new THREE.MeshBasicMaterial({ side: THREE.BackSide }),
      Math.max(n, 1),
    );
    this.halos.count = 0;
    this.halos.frustumCulled = false;

    const lineGeo = new THREE.BufferGeometry();
    const p = new Float32Array(e * 6);
    for (let j = 0; j < e; j++) {
      const a = ix.src[j]!, b = ix.dst[j]!;
      if (a < 0 || b < 0) continue; // stays (0,0,0)-(0,0,0): invisible
      p.set([this.pos[a * 3]!, this.pos[a * 3 + 1]!, this.pos[a * 3 + 2]!, this.pos[b * 3]!, this.pos[b * 3 + 1]!, this.pos[b * 3 + 2]!], j * 6);
    }
    lineGeo.setAttribute("position", new THREE.BufferAttribute(p, 3));
    lineGeo.setAttribute("color", new THREE.BufferAttribute(new Float32Array(e * 8), 4));
    this.lines = new THREE.LineSegments(lineGeo, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, depthWrite: false }));
    this.lines.frustumCulled = false;
    this.group.add(this.lines, this.nodes, this.halos);
  }

  /** Recolour / rescale from selection, hover, focus and search state (O(N + E), no allocation per item). */
  setView(view: ViewState): void {
    const ix = this.ix;
    if (!ix || !this.nodes || !this.halos || !this.lines) return;
    const prev = this.lastView;
    const structural = !prev || prev.active !== view.active;
    const halosChanged = structural || prev.hoverNode !== view.hoverNode || prev.focusNode !== view.focusNode || prev.matches !== view.matches;
    const edgesChanged = structural || prev.hoverEdge !== view.hoverEdge || prev.focusEdge !== view.focusEdge;
    this.lastView = view;
    const a = view.active;

    if (structural) {
      const m = new THREE.Matrix4(), q = new THREE.Quaternion(), s = new THREE.Vector3(), t = new THREE.Vector3();
      for (let i = 0; i < ix.nodes.length; i++) {
        const on = a.nodeActive[i]!;
        const k = on ? 1 : 0.55;
        t.set(this.pos[i * 3]!, this.pos[i * 3 + 1]!, this.pos[i * 3 + 2]!);
        m.compose(t, q, s.setScalar(this.radii[i]! * k));
        this.nodes.setMatrixAt(i, m);
        this.nodes.setColorAt(i, on ? this.baseColor[i]! : this.dimColor[i]!);
      }
      this.nodes.instanceMatrix.needsUpdate = true;
      if (this.nodes.instanceColor) this.nodes.instanceColor.needsUpdate = true;
    }

    if (halosChanged) {
      const m = new THREE.Matrix4(), q = new THREE.Quaternion(), s = new THREE.Vector3(), t = new THREE.Vector3();
      let h = 0;
      const put = (i: number, color: THREE.Color, grow: number) => {
        t.set(this.pos[i * 3]!, this.pos[i * 3 + 1]!, this.pos[i * 3 + 2]!);
        m.compose(t, q, s.setScalar(this.radii[i]! * grow));
        this.halos!.setMatrixAt(h, m);
        this.halos!.setColorAt(h, color);
        h++;
      };
      const special = new Set<number>([view.focusNode, view.hoverNode, ...view.matches]);
      for (let i = 0; i < ix.nodes.length; i++) {
        if (special.has(i)) continue;
        if (a.nodeSelected[i]) put(i, HALO.selected, 1.4);
      }
      for (const i of view.matches) if (i >= 0 && i !== view.focusNode && i !== view.hoverNode) put(i, HALO.match, 1.6);
      if (view.hoverNode >= 0 && view.hoverNode !== view.focusNode) put(view.hoverNode, HALO.hover, 1.6);
      if (view.focusNode >= 0) put(view.focusNode, HALO.focus, 1.75);
      this.halos.count = h;
      this.halos.instanceMatrix.needsUpdate = true;
      if (this.halos.instanceColor) this.halos.instanceColor.needsUpdate = true;
    }

    if (edgesChanged) {
      const col = (this.lines.geometry.getAttribute("color") as THREE.BufferAttribute);
      const arr = col.array as Float32Array;
      for (let j = 0; j < ix.links.length; j++) {
        let r: number, g: number, b: number, alpha: number;
        if (j === view.focusEdge) [r, g, b, alpha] = [...EDGE_FOCUS, 1];
        else if (j === view.hoverEdge) [r, g, b, alpha] = [1, 1, 1, 1];
        else if (a.edgeSelected[j]) [r, g, b, alpha] = [...EDGE_SELECTED, 1];
        else {
          [r, g, b] = EDGE_NEUTRAL;
          alpha = !a.restricting ? 0.13 : a.edgeActive[j] ? 0.5 : 0.025;
        }
        arr.set([r, g, b, alpha, r, g, b, alpha], j * 8);
      }
      col.needsUpdate = true;
    }
    this.rebuildLabels(view);
  }

  private makeLabel(text: string, at: THREE.Vector3, outward: boolean): SpriteText {
    const label = new SpriteText(text.length > LABEL_MAX_CHARS ? text.slice(0, LABEL_MAX_CHARS - 1) + "…" : text, this.textHeight, "#f0efec");
    label.backgroundColor = "rgba(26,26,25,0.82)";
    label.padding = 2;
    label.borderRadius = 2;
    label.material.depthTest = false;
    label.renderOrder = 999;
    label.position.copy(at);
    if (outward) label.position.add(at.clone().normalize().multiplyScalar(this.spacing * 0.35 + this.textHeight * 0.6));
    const dir = at.clone().normalize();
    const cam = new THREE.Vector3();
    // Labels on the far side of the sphere are faded, not hidden: they are still readable but do not clutter.
    label.onBeforeRender = (_r, _s, camera) => {
      camera.getWorldPosition(cam);
      label.material.opacity = dir.dot(cam.normalize()) > -0.05 ? 1 : 0.28;
    };
    return label;
  }

  private rebuildLabels(view: ViewState): void {
    for (const child of [...this.labels.children]) {
      this.labels.remove(child);
      const s = child as SpriteText;
      s.material.map?.dispose();
      s.material.dispose();
    }
    const ix = this.ix;
    if (!ix) return;
    const nodeIdx: number[] = [];
    const add = (i: number) => i >= 0 && !nodeIdx.includes(i) && nodeIdx.push(i);
    add(view.focusNode); add(view.hoverNode);
    [...view.matches].slice(0, MAX_MATCH_LABELS).forEach(add);
    const sel: number[] = [];
    view.active.nodeSelected.forEach((on, i) => on && sel.push(i));
    sel.sort((x, y) => ix.nodes[y]!.degree - ix.nodes[x]!.degree).slice(0, MAX_SELECTED_LABELS).forEach(add);
    for (const i of nodeIdx) this.labels.add(this.makeLabel(ix.nodes[i]!.label, new THREE.Vector3(this.pos[i * 3], this.pos[i * 3 + 1], this.pos[i * 3 + 2]), true));

    const edgeIdx: number[] = [];
    const addE = (j: number) => j >= 0 && !edgeIdx.includes(j) && edgeIdx.push(j);
    addE(view.focusEdge); addE(view.hoverEdge);
    let n = 0;
    view.active.edgeSelected.forEach((on, j) => on && n++ < MAX_EDGE_LABELS && addE(j));
    for (const j of edgeIdx) {
      const a = ix.src[j]!, b = ix.dst[j]!;
      if (a < 0 || b < 0) continue;
      const mid = new THREE.Vector3((this.pos[a * 3]! + this.pos[b * 3]!) / 2, (this.pos[a * 3 + 1]! + this.pos[b * 3 + 1]!) / 2, (this.pos[a * 3 + 2]! + this.pos[b * 3 + 2]!) / 2);
      this.labels.add(this.makeLabel(ix.links[j]!.predicate.replace(/_/g, " "), mid, false));
    }
  }

  /** Screen-space picking: the node nearest to the camera under the pointer, else the closest edge within a few pixels. */
  pick(clientX: number, clientY: number): Hit | null {
    const ix = this.ix;
    if (!ix) return null;
    const canvas = this.host.renderer().domElement;
    const rect = canvas.getBoundingClientRect();
    const mx = clientX - rect.left, my = clientY - rect.top;
    if (mx < 0 || my < 0 || mx > rect.width || my > rect.height) return null;
    this.project(rect.width, rect.height);
    let best = -1, bestZ = Infinity;
    for (let i = 0; i < ix.nodes.length; i++) {
      if (!this.sv[i]) continue;
      const dx = this.sx[i]! - mx, dy = this.sy[i]! - my;
      const r = Math.max(this.sr[i]!, PICK_NODE_MIN_PX);
      if (dx * dx + dy * dy <= r * r && this.sz[i]! < bestZ) (best = i), (bestZ = this.sz[i]!);
    }
    if (best >= 0) return { kind: "node", index: best };
    let bestE = -1, bestD = PICK_EDGE_PX * PICK_EDGE_PX, bestEZ = Infinity;
    for (let j = 0; j < ix.links.length; j++) {
      const a = ix.src[j]!, b = ix.dst[j]!;
      if (a < 0 || b < 0 || !this.sv[a] || !this.sv[b]) continue;
      const x1 = this.sx[a]!, y1 = this.sy[a]!, x2 = this.sx[b]!, y2 = this.sy[b]!;
      const vx = x2 - x1, vy = y2 - y1, len2 = vx * vx + vy * vy;
      let t = len2 ? ((mx - x1) * vx + (my - y1) * vy) / len2 : 0;
      t = t < 0 ? 0 : t > 1 ? 1 : t;
      const dx = x1 + t * vx - mx, dy = y1 + t * vy - my, d = dx * dx + dy * dy;
      const z = this.sz[a]! + (this.sz[b]! - this.sz[a]!) * t;
      if (d < bestD - 1e-6 || (Math.abs(d - bestD) < 1e-6 && z < bestEZ)) (bestE = j), (bestD = d), (bestEZ = z);
    }
    return bestE >= 0 ? { kind: "edge", index: bestE } : null;
  }

  private project(w: number, h: number): void {
    const cam = this.host.camera() as THREE.PerspectiveCamera;
    cam.updateMatrixWorld();
    const V = cam.matrixWorldInverse.elements, P = cam.projectionMatrix.elements;
    for (let i = 0; i < this.sv.length; i++) {
      const x = this.pos[i * 3]!, y = this.pos[i * 3 + 1]!, z = this.pos[i * 3 + 2]!;
      const vx = V[0]! * x + V[4]! * y + V[8]! * z + V[12]!, vy = V[1]! * x + V[5]! * y + V[9]! * z + V[13]!, vz = V[2]! * x + V[6]! * y + V[10]! * z + V[14]!;
      const cx = P[0]! * vx + P[4]! * vy + P[8]! * vz + P[12]!, cy = P[1]! * vx + P[5]! * vy + P[9]! * vz + P[13]!;
      const cz = P[2]! * vx + P[6]! * vy + P[10]! * vz + P[14]!, cw = P[3]! * vx + P[7]! * vy + P[11]! * vz + P[15]!;
      if (cw <= 1e-6) { this.sv[i] = 0; continue; }
      this.sv[i] = 1;
      this.sx[i] = (cx / cw * 0.5 + 0.5) * w;
      this.sy[i] = (-(cy / cw) * 0.5 + 0.5) * h;
      this.sz[i] = cz / cw;
      this.sr[i] = this.radii[i]! * (h / 2) * P[5]! / cw;
    }
  }

  node3D(i: number): THREE.Vector3 {
    return new THREE.Vector3(this.pos[i * 3], this.pos[i * 3 + 1], this.pos[i * 3 + 2]);
  }

  private clearMeshes(): void {
    for (const o of [this.lines, this.nodes, this.halos]) {
      if (!o) continue;
      this.group.remove(o);
      o.geometry.dispose();
      (o.material as THREE.Material).dispose();
    }
    this.nodes = this.halos = this.lines = undefined;
    this.lastView = undefined;
  }

  dispose(): void {
    this.clearMeshes();
    for (const child of [...this.labels.children]) {
      const s = child as SpriteText;
      s.material.map?.dispose();
      s.material.dispose();
    }
    const scene = this.host.scene();
    scene.remove(this.group, this.labels);
  }
}
