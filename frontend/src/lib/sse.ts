/** Minimal Server-Sent Events parser for `fetch` streams (EventSource cannot POST). */

export interface SseEvent {
  event: string;
  /** JSON-decoded `data` (the raw string if it is not valid JSON). */
  data: unknown;
  id?: string;
}

function parseFrame(frame: string): SseEvent | null {
  let event = "message";
  let id: string | undefined;
  const data: string[] = [];
  for (const line of frame.split("\n")) {
    if (!line || line.startsWith(":")) continue; // blank or comment (keep-alive)
    const colon = line.indexOf(":");
    const field = colon < 0 ? line : line.slice(0, colon);
    let value = colon < 0 ? "" : line.slice(colon + 1);
    if (value.startsWith(" ")) value = value.slice(1);
    if (field === "event") event = value;
    else if (field === "data") data.push(value);
    else if (field === "id") id = value;
  }
  if (!data.length) return null;
  const raw = data.join("\n");
  let parsed: unknown = raw;
  try {
    parsed = JSON.parse(raw);
  } catch {
    /* keep the raw string */
  }
  return { event, data: parsed, id };
}

/**
 * Yields events as they arrive. Frames are separated by a blank line; a frame cut off by a dropped
 * connection is discarded (never yielded half-complete). Cancels the underlying stream when the
 * consumer stops iterating.
 */
export async function* parseSse(body: ReadableStream<Uint8Array>): AsyncGenerator<SseEvent> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      // Normalise CRLF/CR, but hold back a trailing CR: its LF may arrive in the next chunk.
      const held = buf.endsWith("\r") ? "\r" : "";
      buf = buf.slice(0, buf.length - held.length).replace(/\r\n?/g, "\n") + held;
      for (let i = buf.indexOf("\n\n"); i >= 0; i = buf.indexOf("\n\n")) {
        const frame = buf.slice(0, i);
        buf = buf.slice(i + 2);
        const ev = parseFrame(frame);
        if (ev) yield ev;
      }
    }
  } finally {
    await reader.cancel().catch(() => undefined);
  }
}
