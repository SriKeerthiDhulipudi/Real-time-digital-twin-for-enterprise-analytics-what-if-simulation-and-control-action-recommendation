#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "Installing Python dependencies..."
python -m pip install -r requirements.txt

echo "Running test suite..."
python -m pytest

echo "Starting F09 Enterprise Decision Twin at http://127.0.0.1:8009 ..."
exec python server.py
