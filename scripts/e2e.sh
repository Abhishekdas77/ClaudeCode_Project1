#!/usr/bin/env bash
# End-to-end check: start the backend on a throw-away index, ingest the sample corpus, ask one question per practice
# area on every engine, run a 6-question benchmark, assert the 4 KPIs are populated, stop the backend.
#
#   scripts/e2e.sh                 hermetic: offline LLM stand-in + heuristic extractor (no keys, no credits)
#   E2E_REAL_LLM=1 scripts/e2e.sh  use the LLM configured in .env (spends credits; faithfulness is LLM-judged)
#   E2E_PORT=8765 E2E_RERANK=cross_encoder|none (default none: faster) PYTHON=python
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-python}"
PORT="${E2E_PORT:-8765}"
WORK="$(mktemp -d)"
LOG="$WORK/server.log"
cleanup() { [[ -n "${PID:-}" ]] && kill "$PID" 2>/dev/null && wait "$PID" 2>/dev/null || true; rm -rf "$WORK"; }
trap cleanup EXIT

SERVE_ARGS=(--port "$PORT" --index "$WORK/index" --results "$WORK/results" --rerank "${E2E_RERANK:-none}")
CHECK_ARGS=()
if [[ "${E2E_REAL_LLM:-0}" == "1" ]]; then
  echo "[e2e] real LLM from .env"
else
  echo "[e2e] hermetic mode: offline LLM stand-in, heuristic extractor"
  # An empty key in the env is ignored by Settings, so select a provider that has no key to force 'not configured'.
  export LLM_PROVIDER=anthropic ANTHROPIC_API_KEY= ANTHROPIC_MODEL=
  SERVE_ARGS+=(--offline-llm --extractor heuristic)
  CHECK_ARGS+=(--allow-offline)
fi

cd "$ROOT/backend"
"$PY" -m app.cli serve "${SERVE_ARGS[@]}" >"$LOG" 2>&1 &
PID=$!
for _ in $(seq 1 180); do
  curl -fs "http://127.0.0.1:$PORT/api/health" >/dev/null 2>&1 && break
  kill -0 "$PID" 2>/dev/null || { echo "[e2e] backend died:"; tail -30 "$LOG"; exit 1; }
  sleep 1
done
curl -fs "http://127.0.0.1:$PORT/api/health" >/dev/null || { echo "[e2e] backend did not start:"; tail -30 "$LOG"; exit 1; }

"$PY" -I "$ROOT/scripts/e2e_check.py" "http://127.0.0.1:$PORT" "${CHECK_ARGS[@]}" || { echo "--- server log tail ---"; tail -30 "$LOG"; exit 1; }
