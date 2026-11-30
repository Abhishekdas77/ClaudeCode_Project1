/**
 * Entity-type colours (categorical, dark surface).
 *
 * Hues are the validated DARK column of the reference palette, in its fixed slot order; the validator
 * (`validate_palette.js --mode dark --surface #1a1a19`) passes the 8 slots on ADJACENT pairs
 * (worst CVD ΔE 8.4, normal-vision ΔE 19.3, all >= 3:1 on the surface) and fails them on ALL pairs, which is
 * the known 3-series cap for scatter-like forms. The sphere layout therefore puts each entity type in its own
 * latitude band, bands ordered by slot, so spatial neighbours are slot neighbours; identity is also carried by the
 * legend, tooltips and the details panel (never colour alone).
 *
 * Color follows the TYPE (fixed table), never its frequency or rank: filtering the graph cannot repaint nodes.
 */
export const SURFACE = "#1a1a19";
export const OTHER_COLOR = "#8c8b86";

/** Fixed type -> slot assignment: the extractor's whole vocabulary. */
export const TYPE_SLOTS: readonly { type: string; color: string }[] = [
  { type: "Authority", color: "#3987e5" }, // 1 blue
  { type: "Statute/Section", color: "#d95926" }, // 2 orange
  { type: "Circular", color: "#199e70" }, // 3 aqua
  { type: "Clause", color: "#c98500" }, // 4 yellow
  { type: "Penalty", color: "#d55181" }, // 5 magenta
  { type: "Obligation", color: "#0ca30c" }, // 6 green
  { type: "Threshold", color: "#9085e9" }, // 7 violet
  { type: "Party", color: "#e66767" }, // 8 red
];

const SLOT_OF = new Map(TYPE_SLOTS.map((s, i) => [s.type, i]));

/** Band order of a type: its slot, unknown types after all slots (their own colour: neutral "Other"). */
export const typeRank = (type: string): number => SLOT_OF.get(type) ?? TYPE_SLOTS.length;
export const typeColor = (type: string): string => TYPE_SLOTS[SLOT_OF.get(type) ?? -1]?.color ?? OTHER_COLOR;

export function hexToRgb(hex: string): [number, number, number] {
  const n = parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

/** Blend a colour toward the surface (used for dimmed marks; no alpha on instanced meshes). */
export function blendToSurface(hex: string, keep: number): [number, number, number] {
  const [r, g, b] = hexToRgb(hex);
  const [sr, sg, sb] = hexToRgb(SURFACE);
  return [sr + (r - sr) * keep, sg + (g - sg) * keep, sb + (b - sb) * keep];
}
