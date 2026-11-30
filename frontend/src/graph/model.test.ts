import { describe, expect, it } from "vitest";
import type { GraphLinkData, GraphNodeData } from "../api/responses";
import { buildIndex, computeActive, neighbourhood, searchNodes, toggled } from "./model";
import { blendToSurface, OTHER_COLOR, TYPE_SLOTS, typeColor, typeRank } from "./palette";
import { fibonacciPoint, layoutSphere, nodeRadii } from "./sphereLayout";

const node = (id: string, type = "Clause", degree = 1, community = 0, aliases: string[] = []): GraphNodeData =>
  ({ id, label: id.toUpperCase(), type, aliases, degree, doc_ids: [], chunk_count: 1, community, practice_areas: [] });
const link = (id: string, source: string, target: string): GraphLinkData => ({ id, source, target, predicate: "REFERS_TO", confidence: 1, evidence_chunk_ids: [] });

// a - b - c - d   plus   e isolated;  links l1 (a-b) l2 (b-c) l3 (c-d)
const nodes = ["a", "b", "c", "d", "e"].map((id) => node(id));
const links = [link("l1", "a", "b"), link("l2", "b", "c"), link("l3", "c", "d")];
const ix = buildIndex(nodes, links);
const ids = (arr: Uint8Array, names: string[]) => names.filter((_, i) => arr[i]);

describe("computeActive mirrors the backend GraphFilter", () => {
  it("no selection: everything is active and nothing is restricted", () => {
    const s = computeActive(ix, new Set(), new Set());
    expect([s.activeNodes, s.activeEdges, s.restricting]).toEqual([5, 3, false]);
  });
  it("selected nodes: only they are active; edges need BOTH endpoints", () => {
    const s = computeActive(ix, new Set(["a", "b", "d"]), new Set());
    expect(ids(s.nodeActive, ["a", "b", "c", "d", "e"])).toEqual(["a", "b", "d"]);
    expect(ids(s.edgeActive, ["l1", "l2", "l3"])).toEqual(["l1"]); // l3 needs c too
    expect([s.activeNodes, s.activeEdges, s.restricting]).toEqual([3, 1, true]);
  });
  it("selected edges alone: every node stays active, only those edges are", () => {
    const s = computeActive(ix, new Set(), new Set(["l2"]));
    expect([s.activeNodes, s.activeEdges]).toEqual([5, 1]);
  });
  it("nodes + edges: an edge must satisfy both rules", () => {
    const s = computeActive(ix, new Set(["a", "b", "c"]), new Set(["l1", "l3"]));
    expect(ids(s.edgeActive, ["l1", "l2", "l3"])).toEqual(["l1"]); // l2 not selected, l3's endpoint d not selected
  });
  it("counts selected ids that are not in the loaded view", () => {
    const s = computeActive(ix, new Set(["a", "zzz"]), new Set(["l1", "gone"]));
    expect(s.hiddenSelected).toEqual({ nodes: 1, edges: 1 });
  });
  it("ignores links whose endpoint is missing from the export", () => {
    const part = buildIndex(nodes, [link("lx", "a", "nope")]);
    expect(computeActive(part, new Set(), new Set()).activeEdges).toBe(0);
  });
});

describe("neighbourhood", () => {
  it("expands k undirected hops from the seeds", () => {
    expect([...neighbourhood(ix, ["a"], 0)]).toEqual(["a"]);
    expect([...neighbourhood(ix, ["a"], 1)].sort()).toEqual(["a", "b"]);
    expect([...neighbourhood(ix, ["a"], 2)].sort()).toEqual(["a", "b", "c"]);
    expect([...neighbourhood(ix, ["d"], 9)].sort()).toEqual(["a", "b", "c", "d"]); // e is unreachable
    expect([...neighbourhood(ix, ["b"], 1)].sort()).toEqual(["a", "b", "c"]); // both directions
    expect([...neighbourhood(ix, ["a", "d"], 1)].sort()).toEqual(["a", "b", "c", "d"]);
    expect(neighbourhood(ix, ["nope"], 3).size).toBe(0);
  });
});

describe("searchNodes", () => {
  const ns = [node("s1", "Clause", 1, 0, ["Sec. 143A"]), node("sec-143a", "Statute/Section", 5), node("other", "Clause", 9), node("143", "Clause", 2)];
  it("ranks exact, then prefix, then substring, then degree; matches aliases; folds case/accents", () => {
    ns[1]!.label = "Section 143A"; ns[3]!.label = "143"; ns[0]!.label = "Clause 9"; ns[2]!.label = "Résumé";
    expect(searchNodes(ns, "143").map((i) => ns[i]!.label)).toEqual(["143", "Section 143A", "Clause 9"]); // exact, substring(5), alias substring(1)
    expect(searchNodes(ns, "resume").map((i) => ns[i]!.label)).toEqual(["Résumé"]);
    expect(searchNodes(ns, "   ")).toEqual([]);
    expect(searchNodes(ns, "zzz")).toEqual([]);
    expect(searchNodes(ns, "1", 2)).toHaveLength(2);
  });
});

describe("toggled", () => {
  it("does not mutate its input and flips membership", () => {
    const a = new Set(["x"]);
    const b = toggled(a, "y");
    expect([...a]).toEqual(["x"]);
    expect([...b].sort()).toEqual(["x", "y"]);
    expect([...toggled(b, "x")]).toEqual(["y"]);
  });
});

describe("sphere layout", () => {
  const many = Array.from({ length: 400 }, (_, i) => node(`n${i}`, TYPE_SLOTS[i % 8]!.type, (i * 7) % 11, i % 13));

  it("puts every node on the sphere, deterministically", () => {
    const a = layoutSphere(many, "type"), b = layoutSphere(many, "type");
    expect(Array.from(a.positions)).toEqual(Array.from(b.positions));
    for (let i = 0; i < many.length; i++) {
      const [x, y, z] = [a.positions[i * 3]!, a.positions[i * 3 + 1]!, a.positions[i * 3 + 2]!];
      expect(Math.hypot(x, y, z)).toBeCloseTo(a.radius, 2);
    }
  });
  it("is near-uniform: no two nodes closer than ~half the typical spacing", () => {
    const l = layoutSphere(many, "type");
    let min = Infinity;
    for (let i = 0; i < many.length; i++)
      for (let j = i + 1; j < many.length; j++)
        min = Math.min(min, Math.hypot(l.positions[i * 3]! - l.positions[j * 3]!, l.positions[i * 3 + 1]! - l.positions[j * 3 + 1]!, l.positions[i * 3 + 2]! - l.positions[j * 3 + 2]!));
    expect(min).toBeGreaterThan(l.spacing * 0.5);
  });
  it("type mode: each type owns one latitude band, bands ordered by palette slot (north to south)", () => {
    const l = layoutSphere(many, "type");
    expect(l.groups.map((g) => g.key)).toEqual(TYPE_SLOTS.map((s) => s.type));
    const yRange = (t: string) => {
      const ys = many.flatMap((d, i) => (d.type === t ? [l.positions[i * 3 + 1]!] : []));
      return [Math.min(...ys), Math.max(...ys)] as const;
    };
    const bands = TYPE_SLOTS.map((s) => yRange(s.type));
    for (let k = 1; k < bands.length; k++) expect(bands[k]![1]).toBeLessThanOrEqual(bands[k - 1]![0] + 1e-3); // no overlap
  });
  it("unknown types get their own trailing band (neutral colour)", () => {
    const l = layoutSphere([node("x", "Mystery"), node("y", "Authority"), node("z", "Zeta")], "type");
    expect(l.groups.map((g) => g.key)).toEqual(["Authority", "Mystery", "Zeta"]);
    expect(typeColor("Mystery")).toBe(OTHER_COLOR);
    expect(typeRank("Mystery")).toBe(8);
  });
  it("community mode groups by community id", () => {
    const l = layoutSphere(many, "community");
    expect(l.groups.map((g) => g.key)).toEqual(Array.from({ length: 13 }, (_, i) => String(i)));
  });
  it("handles empty and single-node graphs", () => {
    expect(layoutSphere([], "type").positions).toHaveLength(0);
    const one = layoutSphere([node("solo")], "type");
    expect(Number.isFinite(one.positions[0]!) && Number.isFinite(one.positions[1]!)).toBe(true);
  });
  it("fibonacciPoint is on the unit sphere and sizes scale with degree", () => {
    const [x, y, z] = fibonacciPoint(7, 50);
    expect(Math.hypot(x, y, z)).toBeCloseTo(1, 6);
    const r = nodeRadii([node("lo", "Clause", 0), node("hi", "Clause", 30)], 10);
    expect(r[0]!).toBeCloseTo(1.4, 5); // 14% of the spacing for an isolated node
    expect(r[1]!).toBeCloseTo(3.6, 5); // 36% for the highest-degree node
    expect(r[1]!).toBeGreaterThan(r[0]!);
    const capped = nodeRadii([node("lo", "Clause", 0), node("hi", "Clause", 30)], 10, 2);
    expect(Array.from(capped)).toEqual([1.4, 2].map((v) => Math.fround(v))); // 1.4 is under the cap, 3.6 is cut to 2
  });
});

describe("palette", () => {
  it("assigns colour by type, independent of what is loaded", () => {
    expect(typeColor("Authority")).toBe(TYPE_SLOTS[0]!.color);
    expect(typeColor("Party")).toBe(TYPE_SLOTS[7]!.color);
    expect(new Set(TYPE_SLOTS.map((s) => s.color)).size).toBe(8);
  });
  it("dims by blending toward the surface", () => {
    expect(blendToSurface("#ffffff", 0)).toEqual([0x1a, 0x1a, 0x19]);
    expect(blendToSurface("#ffffff", 1)).toEqual([255, 255, 255]);
  });
});
