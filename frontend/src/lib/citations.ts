import type { Citation } from "../api/responses";

export const CITE_SCHEME = "cite:";

/**
 * Turn the backend's validated inline tags (`[Doc · p.1 · §Para 1]`) into markdown links
 * `[c1](cite:c1)` that the renderer shows as clickable chips. Only tags of citations the backend
 * kept are linked, so anything else in the text stays plain text.
 */
export function linkifyCitations(answer: string, citations: readonly Citation[]): string {
  let out = answer;
  // Longest tag first: "[… #10]" must not be consumed by "[… #1]" style prefixes.
  for (const c of [...citations].sort((a, b) => b.tag.length - a.tag.length)) {
    if (c.tag) out = out.split(c.tag).join(`[${c.citation_id}](${CITE_SCHEME}${encodeURIComponent(c.citation_id)})`);
  }
  return out;
}

export function citationIdFromHref(href: string | undefined): string | null {
  return href?.startsWith(CITE_SCHEME) ? decodeURIComponent(href.slice(CITE_SCHEME.length)) : null;
}

/** "1-based position" label used on chips; falls back to the id. */
export function chipLabel(id: string, citations: readonly Citation[]): string {
  const i = citations.findIndex((c) => c.citation_id === id);
  return i >= 0 ? String(i + 1) : id;
}

export function describeSource(c: Pick<Citation, "doc" | "page" | "section">): string {
  return `${c.doc} · ${c.page != null ? `p.${c.page}` : "page n/a"}${c.section ? ` · §${c.section}` : ""}`;
}
