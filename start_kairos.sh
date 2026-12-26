#!/usr/bin/env bash
set -euo pipefail
python ml/04_benchmark_baselines.py
uvicorn backend.main:app --host 127.0.0.1 --port 8000 &
PID=$!
trap "kill $PID 2>/dev/null || true" EXIT
for i in $(seq 1 30); do
  if curl -sf http://127.0.0.1:8000/api/v1/health >/dev/null; then
    curl -s http://127.0.0.1:8000/api/v1/health
    echo ""
    wait $PID
    exit 0
  fi
  sleep 0.2
done
exit 1
