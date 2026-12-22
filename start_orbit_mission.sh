#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin:${PATH:-}"

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

LOG_DIR="$PROJECT_DIR/logs"
LOG_FILE="$LOG_DIR/mission_control.log"
PID_FILE="/tmp/satellite_orbit_prediction.pid"
PORT_FILE="/tmp/satellite_orbit_prediction.port"

mkdir -p "$LOG_DIR"
touch "$LOG_FILE"

if [[ -f "$HOME/.local/share/icons/satellite-orbit-prediction.png" ]]; then
  ICON_REF="$HOME/.local/share/icons/satellite-orbit-prediction.png"
else
  ICON_REF="$HOME/.local/share/icons/satellite-orbit-prediction.svg"
fi

notify() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1: $2" >> "$LOG_FILE"
  if command -v notify-send >/dev/null 2>&1; then
    notify-send -i "$ICON_REF" "$1" "$2" 2>/dev/null || true
  fi
}

# Support stopping the background server via --stop
if [[ "${1:-}" == "--stop" ]]; then
  if [[ -f "$PID_FILE" ]]; then
    OLD_PID="$(cat "$PID_FILE" 2>/dev/null || true)"
    if [[ "$OLD_PID" =~ ^[0-9]+$ ]] && kill -0 "$OLD_PID" 2>/dev/null; then
      kill "$OLD_PID" 2>/dev/null || true
      sleep 1
      if kill -0 "$OLD_PID" 2>/dev/null; then
        kill -9 "$OLD_PID" 2>/dev/null || true
      fi
    fi
  fi
  if [[ -f "$PORT_FILE" ]]; then
    OLD_PORT="$(cat "$PORT_FILE" 2>/dev/null || true)"
    if [[ "$OLD_PORT" =~ ^[0-9]+$ ]]; then
      pkill -f "streamlit run app.py --server.port ${OLD_PORT}" 2>/dev/null || true
    fi
  fi
  rm -f "$PID_FILE" "$PORT_FILE"
  notify "Satellite Orbit Prediction" "Server stopped."
  exit 0
fi

REQUESTED_PORT="${1:-}"
START_PORT="${REQUESTED_PORT:-8503}"

if [[ ! -f ".venv/bin/activate" ]]; then
  notify "Satellite Orbit Prediction" "Error: .venv missing at $PROJECT_DIR/.venv"
  exit 1
fi

# Reuse existing live server when no custom port is passed
if [[ -z "$REQUESTED_PORT" && -f "$PORT_FILE" ]]; then
  EXISTING_PORT="$(cat "$PORT_FILE" 2>/dev/null || true)"
  if [[ "$EXISTING_PORT" =~ ^[0-9]+$ ]] && curl -fsS "http://localhost:${EXISTING_PORT}/_stcore/health" >/dev/null 2>&1; then
    nohup xdg-open "http://localhost:${EXISTING_PORT}" >/dev/null 2>&1 </dev/null &
    exit 0
  fi
fi

# Activate virtualenv safely under set -u
set +u
# shellcheck disable=SC1091
source ".venv/bin/activate"
set -u

find_free_port() {
  local start="$1"
  local p="$start"
  while (( p < start + 50 )); do
    if ! "$PROJECT_DIR/.venv/bin/python" -c "import socket,sys; s=socket.socket(); r=s.connect_ex(('127.0.0.1',$p)); s.close(); sys.exit(0 if r==0 else 1)" 2>/dev/null; then
      echo "$p"
      return 0
    fi
    p=$((p + 1))
  done
  return 1
}

PORT="$(find_free_port "$START_PORT")"
URL="http://localhost:${PORT}"

echo "=== Starting Satellite Orbit Prediction on ${URL} ($(date)) ===" > "$LOG_FILE"

nohup "$PROJECT_DIR/.venv/bin/streamlit" run app.py \
  --server.port "${PORT}" \
  --server.headless true \
  --browser.gatherUsageStats false \
  </dev/null >>"$LOG_FILE" 2>&1 &

APP_PID=$!
echo "$APP_PID" > "$PID_FILE"
echo "$PORT" > "$PORT_FILE"
disown "$APP_PID" 2>/dev/null || true

# Wait quietly until Streamlit responds, then open browser
for _ in $(seq 1 60); do
  if ! kill -0 "$APP_PID" 2>/dev/null; then
    rm -f "$PID_FILE" "$PORT_FILE"
    notify "Satellite Orbit Prediction" "Failed to start. Check log: $LOG_FILE"
    exit 1
  fi
  if curl -fsS "${URL}/_stcore/health" >/dev/null 2>&1; then
    notify "Satellite Orbit Prediction" "Running at ${URL}"
    nohup xdg-open "$URL" >/dev/null 2>&1 </dev/null &
    exit 0
  fi
  sleep 0.5
done

notify "Satellite Orbit Prediction" "Timed out starting server. Check log: $LOG_FILE"
exit 1
