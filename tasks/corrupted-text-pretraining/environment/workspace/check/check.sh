#!/bin/bash
set -euo pipefail
export PATH="/opt/conda/bin:$PATH"
ldconfig 2>/dev/null || true
exec python -I -B /workspace/check/check.py "$@"
