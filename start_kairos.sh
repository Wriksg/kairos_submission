#!/usr/bin/env bash
set -euo pipefail

export KAIROS_ROOT_DIR="${KAIROS_ROOT_DIR:-$(pwd)}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"

uvicorn backend.main:app --host "$HOST" --port "$PORT" &
PID=$!
trap 'kill $PID 2>/dev/null || true' EXIT

for _ in $(seq 1 30); do
  if curl -sf "http://${HOST}:${PORT}/api/v1/health" >/dev/null; then
    echo "KAIROS backend healthy on http://${HOST}:${PORT}"
    wait "$PID"
    exit 0
  fi
  sleep 0.5
done

echo "Health check failed" >&2
exit 1
