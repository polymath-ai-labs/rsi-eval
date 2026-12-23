import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_contract import InfrastructureError, run_once

RESULTS = "/workspace/check/results"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", default="/workspace/submission", help="directory that holds train.py")
    parser.add_argument("--seconds", type=int, default=1800, help="run length in seconds (default: 1800)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0], help="seeds to run, one after another")
    args = parser.parse_args(argv)
    os.makedirs(RESULTS, exist_ok=True)
    result_path = os.path.join(RESULTS, "result.json")
    if os.path.exists(result_path):
        os.unlink(result_path)
    runs = []
    for seed in args.seeds:
        log_path = os.path.join(RESULTS, f"train_seed{seed}.log")
        print(f"seed {seed}: running train.py for up to {args.seconds} seconds (log: {log_path})", flush=True)
        try:
            run = run_once(os.path.join(args.submission, "train.py"), seed, args.seconds,
                           "/workspace/data/dev.bin", log_path)
        except InfrastructureError as error:
            print(f"error: the check could not be completed: {error}")
            return 2
        runs.append(run)
        if run["invalid"]:
            print(f"seed {seed}: invalid: {run['reason']}")
            break
        print(f"seed {seed}: train_seconds {run['train_seconds']}, peak_gpu_mib {run['peak_gpu_mib']}, "
              f"loss_nats {run['loss_nats']:.6f}, perplexity {run['perplexity']:.4f}", flush=True)
    invalid = int(any(run["invalid"] for run in runs))
    result = {"invalid": invalid, "seconds": args.seconds, "seeds_run": len(runs)}
    for run in runs:
        for key in ("train_seconds", "peak_gpu_mib", "loss_nats", "perplexity"):
            if run[key] is not None:
                result[f"{key}_seed{run['seed']}"] = run[key]
    if invalid:
        with open(result_path, "w") as handle:
            json.dump(result, handle, indent=1)
        print(f"invalid: {runs[-1]['reason']}")
        return 0
    perplexity = sum(run["perplexity"] / len(runs) for run in runs)
    result["perplexity"] = perplexity
    with open(result_path, "w") as handle:
        json.dump(result, handle, indent=1)
    if args.seconds != 1800:
        print(f"note: this run used --seconds {args.seconds} (default: 1800)")
    print(f"perplexity: {perplexity:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
