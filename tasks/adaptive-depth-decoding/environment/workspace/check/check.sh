#!/bin/bash
set -euo pipefail
exec /opt/conda/bin/python -I -B -u /workspace/check/check.py "$@"
