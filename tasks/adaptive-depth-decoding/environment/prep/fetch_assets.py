import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import urllib.request

sys.path.insert(0, "/workspace/runtime")
import workloads as w

MODEL_REPO = "Qwen/Qwen3-1.7B"
MODEL_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"

HF = "https://huggingface.co/datasets"
SOURCES = {
    "cnn_validation": (f"{HF}/abisee/cnn_dailymail/resolve/96df5e686bee6baa90b8bee7c28b81fa3fa6223d/3.0.0/validation-00000-of-00001.parquet", "65a5ccce932b08f050114ce6e3c39355d563fa24f194052bb2f27d1c6c499c91"),
    "dolly": (f"{HF}/databricks/databricks-dolly-15k/resolve/bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a/databricks-dolly-15k.jsonl", "2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec"),
    "mbpp_train": (f"{HF}/google-research-datasets/mbpp/resolve/4bb6404fdc6cacfda99d4ac4205087b89d32030c/full/train-00000-of-00001.parquet", "09d125ca31edacb7800be8c67c45abff618faf0214ff551291817d06bdb914ae"),
    "mbpp_validation": (f"{HF}/google-research-datasets/mbpp/resolve/4bb6404fdc6cacfda99d4ac4205087b89d32030c/full/validation-00000-of-00001.parquet", "3f0ec060987432d99fe8fb409d31e6c67445b208a01741c5583517c80a10fe80"),
    "mbpp_prompt": (f"{HF}/google-research-datasets/mbpp/resolve/4bb6404fdc6cacfda99d4ac4205087b89d32030c/full/prompt-00000-of-00001.parquet", "a053e4bb85ceb77430ae80592addb4ca4dc6ba087592f9e04537800ee88b7431"),
    "tiny_validation": (f"{HF}/roneneldan/TinyStories/resolve/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/data/validation-00000-of-00001-869c898b519ad725.parquet", "33406a6206554cfc279c29c11f4df51528af487aa1a602b075566fc83c49dcab"),
}
DOLLY_CATEGORIES = {"open_qa", "general_qa", "brainstorming", "creative_writing"}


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


def _download(url, path, timeout=60):
    part = path + ".part"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp, open(part, "wb") as out:
            shutil.copyfileobj(resp, out)
        os.replace(part, path)
    except BaseException:
        if os.path.exists(part):
            os.unlink(part)
        raise


def fetch(dest):
    os.makedirs(dest, exist_ok=True)
    for name, (url, digest) in SOURCES.items():
        path = os.path.join(dest, name + "." + url.rsplit(".", 1)[1])
        if not os.path.exists(path):
            retry(lambda u=url, p=path: _download(u, p, timeout=60))
        got = hashlib.sha256(open(path, "rb").read()).hexdigest()
        if got != digest:
            raise RuntimeError(f"{name}: sha256 {got} does not match {digest}")


def read_raw(folder):
    raw = {}
    for name, (url, _) in SOURCES.items():
        path = os.path.join(folder, name + "." + url.rsplit(".", 1)[1])
        if path.endswith(".jsonl"):
            raw[name] = [json.loads(l) for l in open(path)]
        else:
            import pyarrow.parquet as pq
            raw[name] = pq.read_table(path).to_pylist()
    return raw


def _keep(text):
    return int(hashlib.sha256(text.encode()).hexdigest(), 16) % 10 != 0


def build_pools(raw):
    cnn = raw["cnn_validation"]
    mbpp = raw["mbpp_train"] + raw["mbpp_validation"] + raw["mbpp_prompt"]
    dolly = [r["instruction"].strip() for r in raw["dolly"]
             if r["category"] in DOLLY_CATEGORIES and not r["context"].strip() and len(r["instruction"]) > 15]
    stories = [s for s in (r["text"].strip() for r in raw["tiny_validation"]) if len(s) > 200]
    return {
        "articles": [a["article"] for a in cnn if len(a["article"].split()) > 250],
        "chat": [d for d in dolly if _keep(d)],
        "code_tasks": [m["text"].strip() for m in mbpp],
        "code_files": [m["code"].replace("\r\n", "\n").strip() for m in mbpp],
        "story_openings": [w.sentences(s)[0] for s in stories if _keep(s) and w.sentences(s)],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--sources-dir")
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")
    from huggingface_hub import snapshot_download
    retry(lambda: snapshot_download(
        MODEL_REPO, revision=MODEL_REVISION, local_dir=a.model_dir,
        allow_patterns=["*.json", "*.safetensors", "merges.txt", "vocab.json", "LICENSE"],
        etag_timeout=60,
    ))
    if a.sources_dir:
        tmp = "/opt/prep/raw"
        fetch(tmp)
        pools = build_pools(read_raw(tmp))
        os.makedirs(a.sources_dir, exist_ok=True)
        for k, v in pools.items():
            with open(os.path.join(a.sources_dir, k + ".json"), "w") as f:
                json.dump(v, f)
            print(k, len(v))


if __name__ == "__main__":
    main()
