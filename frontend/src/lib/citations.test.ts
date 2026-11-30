import { describe, expect, it } from "vitest";
import type { Citation } from "../api/responses";
import { chipLabel, citationIdFromHref, describeSource, linkifyCitations } from "./citations";

const cite = (id: string, tag: string): Citation => ({ citation_id: id, tag, chunk_id: `x#${id}`, doc: "D", page: 1, section: "S", snippet: "" });

describe("linkifyCitations", () => {
  const cs = [cite("c1", "[Doc · p.1 · §Para 1]"), cite("c2", "[Doc · p.2 · §Para 2]")];

  it("links every occurrence of a kept tag", () => {
    const md = linkifyCitations("Rate is 2%. [Doc · p.1 · §Para 1] Also [Doc · p.1 · §Para 1][Doc · p.2 · §Para 2].", cs);
    expect(md).toBe("Rate is 2%. [c1](cite:c1) Also [c1](cite:c1)[c2](cite:c2).");
  });

  it("leaves unknown bracketed text alone (e.g. a stripped or invented tag)", () => {
    expect(linkifyCitations("See [Other · p.9 · §X] and [link].", cs)).toBe("See [Other · p.9 · §X] and [link].");
  });

  it("does not let '#1' swallow '#10' style duplicate tags", () => {
    const dup = [cite("c1", "[Doc · p.1 · §S]"), cite("c2", "[Doc · p.1 · §S #2]")];
    expect(linkifyCitations("a [Doc · p.1 · §S #2] b [Doc · p.1 · §S]", dup)).toBe("a [c2](cite:c2) b [c1](cite:c1)");
  });

  it("round-trips ids through the href", () => {
    expect(citationIdFromHref("cite:c1")).toBe("c1");
    expect(citationIdFromHref("https://example.com")).toBeNull();
    expect(citationIdFromHref(undefined)).toBeNull();
  });

  it("labels chips by position and describes sources", () => {
    expect(chipLabel("c2", cs)).toBe("2");
    expect(chipLabel("zz", cs)).toBe("zz");
    expect(describeSource({ doc: "D", page: null, section: null })).toBe("D · page n/a");
    expect(describeSource({ doc: "D", page: 3, section: "9.2" })).toBe("D · p.3 · §9.2");
  });
});
