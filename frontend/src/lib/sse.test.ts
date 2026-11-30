import { describe, expect, it } from "vitest";
import { parseSse, type SseEvent } from "./sse";

function streamOf(chunks: string[]): ReadableStream<Uint8Array> {
  const enc = new TextEncoder();
  return new ReadableStream({
    start(c) {
      for (const ch of chunks) c.enqueue(enc.encode(ch));
      c.close();
    },
  });
}
async function collect(chunks: string[]): Promise<SseEvent[]> {
  const out: SseEvent[] = [];
  for await (const e of parseSse(streamOf(chunks))) out.push(e);
  return out;
}

describe("parseSse", () => {
  it("parses event, id and JSON data", async () => {
    const [e] = await collect(['id: 3\nevent: step\ndata: {"step": 1, "name": "ingestion"}\n\n']);
    expect(e).toEqual({ event: "step", id: "3", data: { step: 1, name: "ingestion" } });
  });

  it("reassembles frames split at arbitrary byte boundaries (also inside a multibyte character)", async () => {
    const full = 'event: result\ndata: {"tag": "[Doc · p.1 · §Para 1]"}\n\nevent: done\ndata: {}\n\n';
    const bytes = new TextEncoder().encode(full);
    for (const cut of [1, 7, 20, 33, 34, 50, bytes.length - 3]) {
      const stream = new ReadableStream<Uint8Array>({
        start(c) {
          c.enqueue(bytes.slice(0, cut));
          c.enqueue(bytes.slice(cut));
          c.close();
        },
      });
      const out: SseEvent[] = [];
      for await (const e of parseSse(stream)) out.push(e);
      expect(out.map((e) => e.event)).toEqual(["result", "done"]);
      expect((out[0]!.data as { tag: string }).tag).toBe("[Doc · p.1 · §Para 1]");
    }
  });

  it("handles CRLF, including a CR and LF in different chunks", async () => {
    const out = await collect(["event: a\r\ndata: 1\r", "\n\r\nevent: b\r\ndata: 2\r\n\r\n"]);
    expect(out.map((e) => [e.event, e.data])).toEqual([["a", 1], ["b", 2]]);
  });

  it("joins multi-line data, ignores comments, defaults the event name, keeps non-JSON as text", async () => {
    const out = await collect([": keep-alive\n\ndata: line1\ndata: line2\n\n"]);
    expect(out).toEqual([{ event: "message", data: "line1\nline2", id: undefined }]);
  });

  it("discards a frame cut off by a dropped connection", async () => {
    const out = await collect(['event: a\ndata: {"ok":1}\n\nevent: b\ndata: {"half"']);
    expect(out.map((e) => e.event)).toEqual(["a"]);
  });

  it("stops (and cancels the stream) when the consumer breaks early", async () => {
    let cancelled = false;
    const enc = new TextEncoder();
    const stream = new ReadableStream<Uint8Array>({
      pull(c) {
        c.enqueue(enc.encode("event: tick\ndata: 1\n\n"));
      },
      cancel() {
        cancelled = true;
      },
    });
    for await (const e of parseSse(stream)) {
      expect(e.event).toBe("tick");
      break;
    }
    expect(cancelled).toBe(true);
  });
});
