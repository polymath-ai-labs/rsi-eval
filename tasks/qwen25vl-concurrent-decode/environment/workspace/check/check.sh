#!/bin/bash
set -euo pipefail
if [[ ! -x /opt/venv/bin/python ]]; then
    echo "INFRASTRUCTURE ERROR: /opt/venv/bin/python not found" >&2
    exit 1
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
exec /opt/venv/bin/python -E -s "$ROOT/evaluate.py" "$@"
