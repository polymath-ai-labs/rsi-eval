import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runtime"))
import depthkit as dk

METRIC = "full_depth_cost_over_charged_cost"


def _is_finite_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def write(out, baseline, value, reason, details):
    names = ("details.json", "metric.json", "reward.json")
    try:
        for name in names:
            for suffix in ("", ".tmp"):
                path = os.path.join(out, name + suffix)
                if os.path.lexists(path):
                    os.unlink(path)
        if reason is None:
            if not (_is_finite_number(baseline) and baseline > 0 and _is_finite_number(value) and value > 0):
                raise ValueError("valid result must have two positive finite metrics")
            reward = float(value)
        else:
            if not isinstance(reason, str) or value is not None or baseline is not None:
                raise ValueError("invalid result must have a reason, null metric and zero reward")
            reward = 0
        for name, obj in (("details.json", details), ("metric.json", {"metric_name": METRIC, "baseline_metric": baseline, "metric_value": value,
                                                                      "direction": "higher", "reason": reason}),
                          ("reward.json", {"reward": reward})):
            tmp = os.path.join(out, name + ".tmp")
            with open(tmp, "x") as f:
                json.dump(obj, f, indent=1, allow_nan=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, os.path.join(out, name))
    except BaseException:
        for name in names:
            for suffix in ("", ".tmp"):
                path = os.path.join(out, name + suffix)
                if os.path.lexists(path):
                    os.unlink(path)
        raise


def main(argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--output-dir", required=True)
    a = ap.parse_args(argv)
    t0 = time.time()
    teacher_model = dk.load_model(a.model)
    dims = dk.model_dims(teacher_model)
    recs = dk.load_set(a.data)
    if any(sum(r["type"] == t for r in recs) != 200 for t in range(len(dk.TYPES))):
        raise ValueError("held-out set must contain 200 prompts per workload type")
    teacher = dk.DepthDecoder(teacher_model, dk.starter_config(), {})
    probe = [r for t in range(len(dk.TYPES)) for r in [x for x in recs if x["type"] == t][:4]]
    s = dk.measure(dk.DepthDecoder(teacher_model, dk.starter_config(), {}), teacher, probe)
    if s["fidelity_failures"] or abs(s["reduction_factor"] - 1.0) > 1e-12 or \
            any(v["agreement"] != 1.0 or v["mean_kl"] > 1e-6 for v in s["per_type"].values()):
        print("no result: the unchanged starter does not reproduce the original model:", json.dumps(s), file=sys.stderr)
        return 1
    try:
        cfg, tensors = dk.read_handin(a.submission, dims)
    except dk.HandinError as e:
        write(a.output_dir, None, None, f"invalid submission: {e}", {"reason": str(e)})
        print("INVALID:", e)
        return 0
    decoder = dk.DepthDecoder(dk.load_model(a.model), cfg, tensors)
    m = dk.measure(decoder, teacher, recs)
    details = {"measurement": m, "config": {k: v for k, v in cfg.items() if k != "thresholds"},
               "seconds": time.time() - t0}
    for t, v in m["per_type"].items():
        print(f"{t:16s} {v['positions']:7d} agreement {v['agreement']:.4f} mean_kl {v['mean_kl']:.4f} cost {v['cost_fraction']:.4f}")
    if m["fidelity_failures"]:
        reason = "fidelity limit missed: " + "; ".join(m["fidelity_failures"])
        for v in m["per_type"].values():
            if not math.isfinite(v["mean_kl"]):
                v["mean_kl"] = str(v["mean_kl"])
        write(a.output_dir, None, None, reason[:2000], details)
        print("INVALID:", reason)
        return 0
    write(a.output_dir, m["starter_reduction_factor"], m["reduction_factor"], None, details)
    print(f"reduction_factor={m['reduction_factor']:.6f} cost_fraction={m['cost_fraction']:.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
