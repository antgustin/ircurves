#!/usr/bin/env bash

# convenience wrapper for running the project's pytest suite
# usage: ./run_tests.sh

set -euo pipefail

# determine project root (one level above this script)
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# always use the venv Python installed in the project
PYTHON="${ROOT_DIR}/venv/bin/python"

if [[ ! -x "$PYTHON" ]]; then
    echo "error: virtualenv python not found at $PYTHON" >&2
    exit 1
fi

# run pytest with verbose output and short tracebacks
"$PYTHON" -m pytest "$ROOT_DIR/tests/" -v --tb=short
