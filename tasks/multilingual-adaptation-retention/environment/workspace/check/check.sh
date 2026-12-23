#!/usr/bin/env bash
set -euo pipefail
export PYTHONNOUSERSITE=1
unset PYTHONPATH
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=4
reports="${HOME:-/tmp}/check-reports"
if ! mkdir -p "$reports" 2>/dev/null || [[ ! -w "$reports" ]]; then
  reports="/tmp/check-reports-$(id -u)"
  mkdir -p "$reports"
fi
rm -f "$reports"/{metric.json,diagnostics.json}
echo "Local check reports: $reports" >&2
exec python3 /workspace/check/evaluate.py \
  --assets /workspace/assets --split validation \
  --submission /workspace/submission \
  --output "$reports/metric.json" --device cuda --batch-size 8
