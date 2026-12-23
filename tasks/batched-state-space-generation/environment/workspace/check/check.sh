#!/usr/bin/env bash
set -euo pipefail
V=/workspace/check
/usr/bin/mkdir -p $V/results
/usr/bin/rm -f $V/results/result.json $V/results/details.json $V/results/environment_unsupported.json
if [[ ! -f /opt/check.sha256 ]] || ! /usr/bin/sha256sum --check --quiet --strict /opt/check.sha256 >/dev/null 2>&1; then
    echo "The files under /workspace/check (or their manifest) were modified; restore the originals before running the local check." >&2
    exit 1
fi
if [[ -f /opt/ssm-env/model-files.txt ]] && ! /usr/bin/find /workspace/models \( -type f -printf 'f %s %p\n' \) -o -printf '%y %p\n' 2>/dev/null \
        | LC_ALL=C /usr/bin/sort | /usr/bin/cmp -s - /opt/ssm-env/model-files.txt; then
    echo "Files under /workspace/models were added, removed or changed; restore the original model before running the local check." >&2
    exit 1
fi
gpu=""
smi_status=1
for smi in /usr/bin/nvidia-smi /usr/local/nvidia/bin/nvidia-smi; do
    if [[ -x "$smi" ]]; then
        set +e
        out="$(/usr/bin/timeout 60 "$smi" --query-gpu=name --format=csv,noheader 2>/dev/null)"
        smi_status=$?
        set -e
        gpu="${out%%$'\n'*}"
        break
    fi
done
if [[ $smi_status -ne 0 || -z "$gpu" ]]; then
    echo "No visible GPU in this sandbox (nvidia-smi status $smi_status, reported: ${gpu:-nothing}); nothing was run." >&2
    exit 1
fi
submission=/workspace/submission
extra=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --quick) extra+=(--quick); shift ;;
        --submission) submission="$2"; shift 2 ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done
exec /opt/venv/bin/python -I -B "$V/harness/runner.py" --sets /workspace/data/dev --set-names dev-a,dev-b \
    --spec /workspace/runtime --model /workspace/models/mamba2-1.3b --consts "$V/harness/consts.json" \
    --starter "$V/starter" --submission "$submission" --write-results \
    "${extra[@]}"
