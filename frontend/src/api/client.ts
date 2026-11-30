/**
 * Typed API client. `schema.d.ts` is GENERATED from the backend's OpenAPI schema:
 *
 *     npm run gen:api      # exports docs/openapi.json from the FastAPI app, then runs openapi-typescript
 *
 * Request bodies, query/path parameters and paths are fully typed from it. Response bodies are NOT yet:
 * the backend routes return plain dicts without `response_model`, so the schema says `{}` for them.
 * Until the backend declares response models, the response shapes the UI relies on are declared by hand
 * in `./responses.ts`; replace them with `components["schemas"][...]` once they are generated.
 */
import createClient from "openapi-fetch";
import type { components, paths } from "./schema";

export const API_BASE: string = import.meta.env.VITE_API_BASE ?? "";
// Resolve `fetch` at call time (not at import time) so tests can stub it.
export const api = createClient<paths>({ baseUrl: API_BASE, fetch: (req) => globalThis.fetch(req) });

export type Schemas = components["schemas"];
export type PracticeArea = NonNullable<Schemas["ChatRequest"]["practice_area"]>;
export type ChatEngine = NonNullable<Schemas["ChatRequest"]["engine"]>;
/** The three concrete engines (the backend's `all` is a request-level convenience, not an engine). */
export type Engine = Exclude<ChatEngine, "all">;
