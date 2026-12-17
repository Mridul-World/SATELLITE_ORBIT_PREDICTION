#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PORT=8502
URL="http://localhost:${PORT}"

echo "========================================================"
echo "  SATELLITE ORBIT PREDICTION - MISSION CONTROL LAUNCHER"
echo "========================================================"

# Reuse existing server if port 8502 is already live
if curl -fsS "${URL}/_stcore/health" >/dev/null 2>&1; then
  echo "Server is already running at ${URL} — opening browser..."
  nohup xdg-open "${URL}" >/dev/null 2>&1 &
  sleep 1
  exit 0
fi

if [ -f ".venv/bin/activate" ]; then
  # shellcheck disable=SC1091
  source ".venv/bin/activate"
fi

# Open default browser as soon as Streamlit reports healthy
(
  for _ in $(seq 1 50); do
    if curl -fsS "${URL}/_stcore/health" >/dev/null 2>&1; then
      nohup xdg-open "${URL}" >/dev/null 2>&1 &
      exit 0
    fi
    sleep 0.5
  done
) &

echo "Starting Orekit & Streamlit Mission Control on ${URL} ..."
echo "Keep this window open while using the app (Ctrl+C to stop)."
if [ -f "run_app.sh" ]; then
  STREAMLIT_SERVER_HEADLESS=true bash run_app.sh || {
    echo ""
    read -r -p "Server stopped. Press Enter to close..."
  }
else
  streamlit run app.py --server.port "${PORT}" --server.headless true || {
    echo ""
    read -r -p "Server stopped. Press Enter to close..."
  }
fi
