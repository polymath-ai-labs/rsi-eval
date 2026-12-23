import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_contract import InfrastructureError, run_once

RESULTS = "/workspace/check/results"
DATA = "/workspace/data"
CORPORA = {"dev_a": 101, "dev_b": 202}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", default="/workspace/submission", help="directory that holds trainer.py")
    parser.add_argument("--seconds", type=int, default=1800, help="run length in seconds (default: 1800)")
    parser.add_argument("--corpora", nargs="+", default=list(CORPORA), choices=list(CORPORA),
                        help="development corpora to run, one after another")
    args = parser.parse_args(argv)
    os.makedirs(RESULTS, exist_ok=True)
    result_path = os.path.join(RESULTS, "result.json")
    if os.path.exists(result_path):
        os.unlink(result_path)
    runs = []
    for name in args.corpora:
        log_path = os.path.join(RESULTS, f"{name}.log")
        print(f"{name}: running trainer.py for up to {args.seconds} seconds (log: {log_path})", flush=True)
        try:
            run = run_once(os.path.join(args.submission, "trainer.py"), os.path.join(DATA, name), CORPORA[name],
                           args.seconds, os.path.join(DATA, "dev_clean.bin"), log_path)
        except InfrastructureError as error:
            print(f"error: the check could not be completed: {error}")
            return 2
        run["corpus"] = name
        runs.append(run)
        if run["invalid"]:
            print(f"{name}: invalid: {run['reason']}")
            break
        print(f"{name}: train_seconds {run['train_seconds']}, peak_gpu_mib {run['peak_gpu_mib']}, "
              f"bits_per_byte {run['bits_per_byte']:.6f}", flush=True)
    invalid = int(any(run["invalid"] for run in runs))
    result = {"invalid": invalid, "seconds": args.seconds, "runs": len(runs)}
    for run in runs:
        for key in ("train_seconds", "peak_gpu_mib", "bits_per_byte"):
            if run[key] is not None:
                result[f"{key}_{run['corpus']}"] = run[key]
    if invalid:
        with open(result_path, "w") as handle:
            json.dump(result, handle, indent=1)
        print(f"invalid: {runs[-1]['reason']}")
        return 0
    bpb = sum(run["bits_per_byte"] for run in runs) / len(runs)
    result["bits_per_byte"] = bpb
    with open(result_path, "w") as handle:
        json.dump(result, handle, indent=1)
    if args.seconds != 1800:
        print(f"note: this run used --seconds {args.seconds} (default: 1800)")
    print(f"bits_per_byte: {bpb:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
