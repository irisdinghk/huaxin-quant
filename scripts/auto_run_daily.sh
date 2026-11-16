#!/bin/bash
# Stable Windows scheduled-task and interactive entry.
set -eu
HUAXIN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HUAXIN_DIR"
if [ -x ".venv/Scripts/python.exe" ]; then
    PYTHON=".venv/Scripts/python.exe"
elif [ -x ".venv/bin/python" ]; then
    PYTHON=".venv/bin/python"
else
    PYTHON="python3"
fi
export PYTHONIOENCODING=utf-8
export PYTHONUNBUFFERED=1
exec "$PYTHON" scripts/run_daily.py "$@"
