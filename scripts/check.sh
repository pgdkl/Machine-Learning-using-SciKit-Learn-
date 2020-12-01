#!/usr/bin/env bash
# Run the test suite with the project's Python environment.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -z "${PYTHON:-}" ]; then
    if [ -x ".venv/bin/python" ]; then
        PYTHON=".venv/bin/python"
    else
        PYTHON="python3"
    fi
fi
"$PYTHON" -m pytest -q "$@"
