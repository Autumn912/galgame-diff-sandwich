#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if ! command -v python3 >/dev/null 2>&1; then
  echo "Python 3.10+ not found. Please install Python 3 first."
  exit 1
fi

if [ ! -d ".venv" ]; then
  echo "Creating virtual environment (.venv)..."
  python3 -m venv .venv
fi

source .venv/bin/activate

if ! python -c "import flask, cv2, numpy, PIL" >/dev/null 2>&1; then
  echo "Installing dependencies..."
  python -m pip install -r requirements.txt
fi

echo "Starting Galgame Diff Sandwich at http://127.0.0.1:8765 ..."
python app.py
