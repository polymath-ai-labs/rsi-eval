import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runtime"))
import depthkit as dk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", default="/workspace/submission")
    ap.add_argument("--data", default="/workspace/data/dev.npz")
    ap.add_argument("--model", default="/opt/model")
    ap.add_argument("--per-type", type=int, default=0, help="use only the first N records of each type (0: all)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--out", default="/workspace/check/result.json")
    a = ap.parse_args()
    if os.path.lexists(a.out):
        os.unlink(a.out)
    t0 = time.time()
    result = {"invalid": 1}
    teacher_model = dk.load_model(a.model)
    dims = dk.model_dims(teacher_model)
    try:
        cfg, tensors = dk.read_handin(a.submission, dims)
    except dk.HandinError as e:
        return finish(a, result, f"INVALID: {e}")
    recs = dk.load_set(a.data)
    if a.per_type:
        recs = [r for t in range(len(dk.TYPES)) for r in [x for x in recs if x["type"] == t][:a.per_type]]
    teacher = dk.DepthDecoder(teacher_model, dk.starter_config(), {})
    decoder = dk.DepthDecoder(dk.load_model(a.model), cfg, tensors)
    m = dk.measure(decoder, teacher, recs, a.batch_size)
    print(f"{'type':16s} {'positions':>9s} {'agreement':>9s} {'mean_kl':>8s} {'cost':>7s}")
    for t, v in m["per_type"].items():
        print(f"{t:16s} {v['positions']:9d} {v['agreement']:9.4f} {v['mean_kl']:8.4f} {v['cost_fraction']:7.4f}")
    print(f"limits: agreement >= {dk.AGREE_MIN} and mean KL <= {dk.KL_MAX} in every type; {time.time() - t0:.0f} s")
    result = {"invalid": int(bool(m["fidelity_failures"])), "reduction_factor": m["reduction_factor"],
              "cost_fraction": m["cost_fraction"], "positions": m["positions"],
              "per_type": m["per_type"], "fidelity_failures": m["fidelity_failures"]}
    if m["fidelity_failures"]:
        return finish(a, result, "INVALID: " + "; ".join(m["fidelity_failures"]))
    return finish(a, result, f"reduction_factor={m['reduction_factor']:.4f} (charged cost {m['cost_fraction']:.4f} of full depth)")


def finish(a, result, line):
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out + ".tmp", "w") as f:
        json.dump(result, f, indent=1)
    os.replace(a.out + ".tmp", a.out)
    print(f"result written to {a.out}")
    print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
