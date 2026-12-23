from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import traceback

HARNESS_DIR = Path(__file__).resolve().parent
if str(HARNESS_DIR) not in sys.path:
    sys.path.insert(0, str(HARNESS_DIR))

import evaluate as eval_mod
from adapters import AdapterError
from scoring import invalid_result, metric_payload, summary_metrics


def write_verifier_result(reward_path: Path, result: dict) -> dict[str, float | int]:
    metrics = summary_metrics(result)
    metric = metric_payload(result)
    value = metric["metric_value"]
    baseline = result["baseline_metric"] if value is not None else None
    metric["baseline_metric"] = baseline
    if value is None:
        reward_value: float | int = 0
    else:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("Reward value must be a finite number for valid results")
        reward_value = float(value)
    reward = {"reward": reward_value}
    eval_mod.atomic_write(reward_path.with_name("diagnostics.json"), result["diagnostics"])
    eval_mod.atomic_write(reward_path.with_name("metric.json"), metric)
    eval_mod.atomic_write(reward_path, reward)
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=Path("/opt/assets"))
    parser.add_argument("--split", default="test", help="Prepared data directory within the supplied assets")
    parser.add_argument("--submission", type=Path, default=Path("/workspace/submission"))
    parser.add_argument("--output", type=Path, default=Path("/logs/verifier/reward.json"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args(argv)
    args.output.unlink(missing_ok=True)
    args.output.with_name("metric.json").unlink(missing_ok=True)
    eval_mod.atomic_write(args.output.with_name("diagnostics.json"), {
        "status": "incomplete", "reason": "Evaluation did not complete",
        "raw_metrics_available": False,
    })
    try:
        try:
            result = eval_mod.evaluate(args)
        except (eval_mod.InvalidSubmission, AdapterError) as exc:
            result = invalid_result(f"{type(exc).__name__}: {str(exc)[:1000]}")
        metrics = write_verifier_result(args.output, result)
        print(json.dumps(metrics, allow_nan=False, sort_keys=True))
        return 0
    except Exception as exc:
        args.output.unlink(missing_ok=True)
        args.output.with_name("metric.json").unlink(missing_ok=True)
        diagnostics = {
            "status": "infrastructure_error",
            "reason": f"{type(exc).__name__}: {str(exc)[:1000]}",
            "raw_metrics_available": False,
            "traceback": traceback.format_exc(),
        }
        print(f"Infrastructure error: {diagnostics['reason']}", file=sys.stderr)
        eval_mod.atomic_write(args.output.with_name("diagnostics.json"), diagnostics)
        return 1


if __name__ == "__main__":
    sys.exit(main())
