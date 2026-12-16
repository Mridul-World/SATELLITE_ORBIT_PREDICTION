#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

PORT="${1:-8502}"

if [[ ! -f ".venv/bin/activate" ]]; then
    echo "Error: Virtual environment not found at $PROJECT_DIR/.venv"
    exit 1
fi

source .venv/bin/activate

# Free the target port if a previous Streamlit instance is still running
pkill -f "streamlit run app.py --server.port ${PORT}" 2>/dev/null || true

echo "Starting Satellite Orbit Prediction on http://localhost:${PORT} ..."
exec streamlit run app.py --server.port "${PORT}"
