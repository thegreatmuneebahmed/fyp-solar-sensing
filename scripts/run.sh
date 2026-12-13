#!/usr/bin/env bash
# Start the Solar Sensing app: one Python server for the web page and the API.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PORT="${PORT:-8000}"

echo "Starting Solar Sensing on http://localhost:${PORT} (the models take a moment to load)..."
cd "${ROOT_DIR}"
PORT="${PORT}" exec python3 -m backend.server
