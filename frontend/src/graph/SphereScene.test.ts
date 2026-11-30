import * as THREE from "three";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { GraphLinkData, GraphNodeData } from "../api/responses";
import { buildIndex, computeActive } from "./model";
import { typeColor } from "./palette";
import { SphereScene, type ViewState } from "./SphereScene";
import type { SphereLayout } from "./sphereLayout";

// Text sprites need a 2D canvas (not available in node): a stand-in with the same surface.
vi.mock("three-spritetext", async () => {
  const T = await import("three");
  class SpriteText extends T.Sprite {
    backgroundColor = ""; padding = 0; borderRadius = 0;
    constructor(public text: string) { super(new T.SpriteMaterial()); }
  }
  return { default: SpriteText };
});

const node = (id: string, type = "Clause"): GraphNodeData => ({ id, label: id.toUpperCase(), type, aliases: [], degree: 2, doc_ids: [], chunk_count: 1, community: 0, practice_areas: [] });
const link = (id: string, s: string, t: string): GraphLinkData => ({ id, source: s, target: t, predicate: "REFERS_TO", confidence: 1, evidence_chunk_ids: [] });

// Camera at z=300 looking at the origin: 800x600 canvas, ~2.14 px per world unit, screen centre (400, 300).
const POS = [0, 0, 0, /*n1*/ 0, 0, 60, /*n2*/ 120, 0, 0, /*n3 behind the camera*/ 0, 0, 400, /*n4*/ 120, 90, 0];
const nodes = [node("n0", "Authority"), node("n1", "Statute/Section"), node("n2", "Circular"), node("n3"), node("n4")];
const links = [link("l0", "n2", "n4"), link("l1", "n0", "n2")];
const ix = buildIndex(nodes, links);
const layout = { positions: Float32Array.from(POS), radius: 300, spacing: 20, groups: [] } as SphereLayout;
const radii = Float32Array.from(nodes, () => 10);

function makeScene() {
  const scene3 = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(50, 800 / 600, 1, 2000);
  camera.position.set(0, 0, 300);
  camera.updateProjectionMatrix();
  camera.updateMatrixWorld();
  const renderer = { domElement: { getBoundingClientRect: () => ({ left: 0, top: 0, width: 800, height: 600 }) }, info: { render: { calls: 7 } } };
  const s = new SphereScene({ scene: () => scene3, camera: () => camera, renderer: () => renderer as never });
  s.setData(ix, layout, radii);
  return { s, scene3, camera };
}
const view = (over: Partial<ViewState> = {}, sel: string[] = [], selEdges: string[] = []): ViewState => ({
  active: computeActive(ix, new Set(sel), new Set(selEdges)), hoverNode: -1, hoverEdge: -1, focusNode: -1, focusEdge: -1, matches: new Set(), ...over,
});
const inner = (s: SphereScene) => s as unknown as { nodes: THREE.InstancedMesh; halos: THREE.InstancedMesh; lines: THREE.LineSegments; labels: THREE.Group; group: THREE.Group };
const nodeColor = (s: SphereScene, i: number) => { const c = new THREE.Color(); inner(s).nodes.getColorAt(i, c); return c; };
const nodeScale = (s: SphereScene, i: number) => { const m = new THREE.Matrix4(); inner(s).nodes.getMatrixAt(i, m); return new THREE.Vector3().setFromMatrixScale(m).x; };
const edgeAlpha = (s: SphereScene, j: number) => (inner(s).lines.geometry.getAttribute("color") as THREE.BufferAttribute).array[j * 8 + 3]!;

describe("SphereScene picking (screen space)", () => {
  let s: SphereScene;
  beforeEach(() => { s = makeScene().s; });

  it("returns the node nearest to the camera when several overlap on screen", () => {
    expect(s.pick(400, 300)).toEqual({ kind: "node", index: 1 }); // n1 (z=60) hides n0 (z=0) behind it
  });
  it("hits a node anywhere inside its on-screen radius, not outside", () => {
    expect(s.pick(657, 300)).toEqual({ kind: "node", index: 2 });
    expect(s.pick(657 + 15, 300)).toEqual({ kind: "node", index: 2 }); // radius ~21 px
    expect(s.pick(657 + 60, 300)).toBeNull();
  });
  it("never picks a node behind the camera", () => {
    for (const p of [{ x: 400, y: 300 }, { x: 400, y: 250 }, { x: 380, y: 300 }]) expect(s.pick(p.x, p.y)).not.toEqual({ kind: "node", index: 3 });
  });
  it("picks an edge within a few pixels of its line, and nothing farther away", () => {
    expect(s.pick(528, 300)).toEqual({ kind: "edge", index: 1 }); // midpoint of n0 -> n2
    expect(s.pick(528, 304)).toEqual({ kind: "edge", index: 1 });
    expect(s.pick(528, 330)).toBeNull();
    expect(s.pick(657, 200)).toEqual({ kind: "edge", index: 0 }); // vertical n2 -> n4
  });
  it("prefers a node over an edge passing through it", () => {
    expect(s.pick(657, 300)).toEqual({ kind: "node", index: 2 });
  });
  it("returns null outside the canvas", () => {
    expect(s.pick(-5, 100)).toBeNull();
    expect(s.pick(900, 100)).toBeNull();
  });
  it("reports the host's draw-call count", () => {
    expect(s.drawCalls).toBe(7);
  });
});

describe("SphereScene appearance", () => {
  it("builds a fixed number of objects regardless of graph size", () => {
    const { s, scene3 } = makeScene();
    const g = inner(s).group;
    expect(g.children).toHaveLength(3); // lines + nodes + halos
    expect(scene3.children).toContain(g);
  });

  it("unrestricted: every node in its type colour at full size, edges faint", () => {
    const { s } = makeScene();
    s.setView(view());
    nodes.forEach((n, i) => {
      expect(nodeColor(s, i).getHexString()).toBe(new THREE.Color(typeColor(n.type)).getHexString());
      expect(nodeScale(s, i)).toBeCloseTo(10, 4);
    });
    expect(edgeAlpha(s, 0)).toBeCloseTo(0.13, 5);
    expect(inner(s).halos.count).toBe(0);
  });

  it("restricted: unselected nodes are dimmed (darker, smaller), selected keep colour; edge alpha follows the backend semantics", () => {
    const { s } = makeScene();
    s.setView(view({}, ["n0", "n2"]));
    expect(nodeColor(s, 0).getHexString()).toBe(new THREE.Color(typeColor("Authority")).getHexString());
    const dim = nodeColor(s, 1), full = new THREE.Color(typeColor("Statute/Section"));
    expect(dim.r + dim.g + dim.b).toBeLessThan((full.r + full.g + full.b) * 0.5);
    expect(nodeScale(s, 1)).toBeCloseTo(5.5, 4);
    expect(edgeAlpha(s, 1)).toBeCloseTo(0.5, 5); // n0-n2: both endpoints active
    expect(edgeAlpha(s, 0)).toBeCloseTo(0.025, 5); // n2-n4: n4 inactive
    expect(inner(s).halos.count).toBe(2); // one white halo per selected node
  });

  it("selected edges are fully opaque; the focused one is highlighted differently", () => {
    const { s } = makeScene();
    s.setView(view({}, [], ["l1"]));
    expect(edgeAlpha(s, 1)).toBe(1);
    expect(edgeAlpha(s, 0)).toBeCloseTo(0.025, 5); // edges restricted to l1 only
    const arr = (inner(s).lines.geometry.getAttribute("color") as THREE.BufferAttribute).array;
    const selected = [arr[8]!, arr[9]!, arr[10]!];
    s.setView(view({ focusEdge: 1 }, [], ["l1"]));
    expect([arr[8]!, arr[9]!, arr[10]!]).not.toEqual(selected);
  });

  it("halos: focus and hover get their own halo, and a node is never haloed twice", () => {
    const { s } = makeScene();
    s.setView(view({ focusNode: 2, hoverNode: 1, matches: new Set([4]) }, ["n2"]));
    expect(inner(s).halos.count).toBe(3); // focus(n2, also selected), hover(n1), match(n4)
    s.setView(view({ focusNode: 2 }, ["n2"]));
    expect(inner(s).halos.count).toBe(1);
  });

  it("labels only the focused / hovered / searched / selected items (capped), and edge labels carry the relation", () => {
    const { s } = makeScene();
    s.setView(view({ focusNode: 0, hoverEdge: 1 }, ["n2"]));
    const labels = inner(s).labels.children as unknown as { text: string }[];
    expect(labels.map((l) => l.text).sort()).toEqual(["N0", "N2", "REFERS TO"]);
    s.setView(view());
    expect(inner(s).labels.children).toHaveLength(0);
  });

  it("caps the number of labels so a big selection stays readable, but always labels focus and hover", () => {
    const many = Array.from({ length: 30 }, (_, i) => node(`m${i}`));
    const ix2 = buildIndex(many, []);
    const lay = { positions: Float32Array.from(many.flatMap((_, i) => [i * 5, 0, 0])), radius: 300, spacing: 20, groups: [] } as SphereLayout;
    const sc = makeScene().s;
    sc.setData(ix2, lay, Float32Array.from(many, () => 4));
    const v: ViewState = { active: computeActive(ix2, new Set(many.map((n) => n.id)), new Set()), hoverNode: 29, hoverEdge: -1, focusNode: 28, focusEdge: -1, matches: new Set() };
    sc.setView(v);
    const labels = (inner(sc).labels.children as unknown as { text: string }[]).map((l) => l.text);
    expect(labels).toHaveLength(2 + 8); // focus + hover + 8 most-connected selected
    expect(labels).toContain("M28");
    expect(labels).toContain("M29");
  });

  it("truncates long labels and sizes text from the graph radius, not from node spacing", () => {
    const longNodes = [node("x", "Clause")];
    longNodes[0]!.label = "Clause 9.5 [SAMPLE_deal_mock_spa_with_a_very_long_name]";
    const ix2 = buildIndex(longNodes, []);
    const sc = makeScene().s;
    sc.setData(ix2, { positions: Float32Array.from([0, 0, 0]), radius: 70, spacing: 400, groups: [] } as SphereLayout, Float32Array.from([5]));
    sc.setView({ active: computeActive(ix2, new Set(), new Set()), hoverNode: 0, hoverEdge: -1, focusNode: -1, focusEdge: -1, matches: new Set() });
    const l = inner(sc).labels.children[0] as unknown as { text: string; scale: THREE.Vector3 };
    expect(l.text.length).toBeLessThanOrEqual(30);
    expect(l.text.endsWith("…")).toBe(true);
    expect(sc["textHeight" as keyof typeof sc]).toBeCloseTo(70 * 0.045, 5); // spacing 400 must not make the text huge
  });

  it("hover-only changes do not recolour the nodes (only halos/labels)", () => {
    const { s } = makeScene();
    const v = view({}, ["n0"]);
    s.setView(v);
    const before = Float32Array.from(inner(s).nodes.instanceMatrix.array);
    inner(s).nodes.instanceMatrix.array.fill(-1); // poison: a recolour pass would overwrite it
    s.setView({ ...v, hoverNode: 2 });
    expect(Array.from(inner(s).nodes.instanceMatrix.array).every((x) => x === -1)).toBe(true);
    expect(before.length).toBeGreaterThan(0);
  });

  it("dispose removes everything from the scene", () => {
    const { s, scene3 } = makeScene();
    s.setView(view({ focusNode: 1 }));
    s.dispose();
    expect(scene3.children).toHaveLength(0);
  });
});
