import argparse, hashlib, json, os, sys, time
import numpy as np

os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from garble import Channel

M = np.uint64(1099511628211)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def windows(b):
    x = np.frombuffer(b, dtype=np.uint8).astype(np.uint64)
    if len(x) < 50:
        return np.zeros(0, np.uint64)
    h = np.zeros(len(x) - 49, np.uint64)
    with np.errstate(over="ignore"):
        for k in range(50):
            h = h * M + x[k:len(x) - 49 + k]
    return h


def retry(fn, attempts=5, base_delay=2.0, max_delay=60.0):
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as err:
            if attempt == attempts:
                raise
            delay = min(max_delay, base_delay * (2 ** (attempt - 1)))
            print(f"retry {attempt}/{attempts - 1} in {delay:.0f}s after {type(err).__name__}: {err}",
                  file=sys.stderr, flush=True)
            time.sleep(delay)


def load_docs(spec):
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    remote = f"datasets/{spec['repo']}@{spec['revision']}/{spec['file']}"

    def _fetch():
        with HfFileSystem().open(remote, "rb") as handle:
            return pq.read_table(handle, columns=["text"])

    table = retry(_fetch)
    docs, seen = [], set()
    for text in table.column("text").to_pylist():
        b = text.encode("utf-8", "ignore")
        if 800 <= len(b) <= 12000 and b.isascii() and b"\x00" not in b:
            h = hashlib.sha1(b).digest()
            if h not in seen:
                seen.add(h)
                docs.append(b)
    np.random.default_rng(spec["shuffle_seed"]).shuffle(docs)
    return docs


def take(docs, start, nbytes):
    out, n, i = [], 0, start
    while n < nbytes:
        out.append(docs[i]); n += len(docs[i]); i += 1
    return out, i


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep", choices=["agent"], required=True)
    a = ap.parse_args()
    spec = json.load(open(a.manifest))
    s = spec["splits"]
    docs = load_docs(spec["source"])
    cand, i = take(docs, 0, s["eval_candidate_bytes"])
    dev_clean, i = take(docs, i, s["dev_clean_bytes"])
    dev_pool, i = take(docs, i, s["pool_bytes"])
    hidden_pool, i = take(docs, i, s["pool_bytes"])
    ref = np.unique(np.concatenate([windows(b"\x00".join(g)) for g in (dev_clean, dev_pool, hidden_pool)]))
    keep = []
    for d in cand:
        w = windows(d)
        p = np.minimum(np.searchsorted(ref, w), len(ref) - 1)
        if not (ref[p] == w).any():
            keep.append(d)
    ev = b"\x00".join(keep)
    if len(ev) < s["eval_bytes"]:
        raise SystemExit(f"only {len(ev)} eval bytes after the overlap filter")
    outs = {"dev_clean.bin": b"\x00".join(dev_clean)[: s["dev_clean_bytes"]]}
    for name, key in spec["dev_channels"].items():
        corpus, nsrc, ncopies = Channel(key).garble_corpus(dev_pool)
        outs[f"{name}/corpus.bin"] = corpus
    info = {"candidate_eval_docs": len(cand), "eval_docs_dropped_for_overlap": len(cand) - len(keep),
            "docs_used": i, "docs_available": len(docs), "sizes": {k: len(v) for k, v in outs.items()},
            "sha256": {k: sha(v) for k, v in outs.items()}}
    print(json.dumps(info, indent=1), flush=True)
    for name, data in outs.items():
        want = spec["sha256"].get(name)
        if want != sha(data):
            raise SystemExit(f"{name}: sha256 {sha(data)} does not match the manifest")
        path = os.path.join(a.out, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as handle:
            handle.write(data)
    return 0


if __name__ == "__main__":
    sys.exit(main())
