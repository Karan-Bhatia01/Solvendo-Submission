#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 3 ]; then
    echo "Usage: $0 <register_a.csv> <register_b.csv> <matches.csv>" >&2
    exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export POLARS_MAX_THREADS=1

if [ -n "${PYTHON_BIN:-}" ]; then
    PY="$PYTHON_BIN"
elif [ -x "$SCRIPT_DIR/.venv/bin/python" ]; then
    PY="$SCRIPT_DIR/.venv/bin/python"
elif [ -x "$SCRIPT_DIR/a-ml-venv/bin/python" ]; then
    PY="$SCRIPT_DIR/a-ml-venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    PY="python3"
else
    PY="python"
fi

if command -v taskset >/dev/null 2>&1; then
    exec taskset -c 0 "$PY" "$SCRIPT_DIR/src/predict.py" "$1" "$2" "$3"
else
    exec "$PY" "$SCRIPT_DIR/src/predict.py" "$1" "$2" "$3"
fi
