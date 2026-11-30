import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// The backend (`python -m app.cli serve`) listens on :8000 and also allows CORS for :5173.
// In dev the proxy keeps requests same-origin, so the client can use relative `/api/...` URLs.
const backend = process.env.VITE_BACKEND_URL ?? "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  build: { chunkSizeWarningLimit: 2200 }, // the lazily loaded graph chunk (three.js) is ~1.9 MB by nature
  test: { environment: "node", include: ["src/**/*.test.ts"], env: { VITE_API_BASE: "http://api.test" } },
  server: { port: 5173, proxy: { "/api": { target: backend, changeOrigin: true } } },
});
