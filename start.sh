#!/usr/bin/env bash
# NOAH LLM launcher — starts API with health-check polling
set -euo pipefail

NOAH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$NOAH_DIR"

# Activate venv if present
[ -d venv ] && source venv/bin/activate || true

# Pre-flight checks
TOKENIZER="training_data/noah_tokenizer.json"
if [ ! -f "$TOKENIZER" ]; then
  echo "[start.sh] Tokenizer missing — training tokenizer..."
  python noah_tokenizer.py
fi

MODEL="noah_tiny.pt"
if [ ! -f "$MODEL" ]; then
  MODEL="noah_small.pt"
fi
if [ ! -f "$MODEL" ]; then
  echo "[start.sh] WARNING: No model found. Using random weights."
  echo "[start.sh] Train first: python noah_train.py --size tiny --epochs 5"
fi

# Determine model size from filename
MODEL_SIZE="tiny"
case "$MODEL" in
  *small*)  MODEL_SIZE="small"  ;;
  *tiny*)   MODEL_SIZE="tiny"   ;;
  *medium*) MODEL_SIZE="medium"  ;;
  *large*)  MODEL_SIZE="large"  ;;
esac

# Launch API server
PORT="${PORT:-8000}"
echo "[start.sh] Starting NOAH API ($MODEL_SIZE) on port $PORT..."
python -u noah_api.py --model-size "$MODEL_SIZE" --host 0.0.0.0 --port "$PORT" &
SERVER_PID=$!

# Health-check polling
echo "[start.sh] Waiting for http://localhost:$PORT/health ..."
for i in $(seq 1 30); do
  if curl -sf "http://localhost:$PORT/health" > /dev/null 2>&1; then
    echo "[start.sh] NOAH is healthy (after ${i}s)"
    echo "[start.sh] API: http://localhost:$PORT"
    echo "[start.sh] Health: curl http://localhost:$PORT/health"
    echo "[start.sh] Chat: curl -X POST http://localhost:$PORT/v1/chat/completions -H 'Content-Type: application/json' -d '{\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}]}'"
    break
  fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[start.sh] ERROR: NOAH died during startup"
    exit 1
  fi
  sleep 1
done

# Graceful shutdown
trap "echo '[start.sh] Stopping NOAH...'; kill -TERM $SERVER_PID 2>/dev/null || true; wait $SERVER_PID 2>/dev/null || true" EXIT INT TERM
wait $SERVER_PID
