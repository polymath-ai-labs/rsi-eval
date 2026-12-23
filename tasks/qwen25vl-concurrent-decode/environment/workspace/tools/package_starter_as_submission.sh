#!/bin/bash
set -euo pipefail
mkdir -p /workspace/submission
rm -rf /workspace/submission/vlm_decode
cp -R /workspace/starter/vlm_decode /workspace/submission/vlm_decode
