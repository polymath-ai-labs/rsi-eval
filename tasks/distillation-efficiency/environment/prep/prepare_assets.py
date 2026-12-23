import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")

EOT = 50256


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


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_teacher(spec, out_dir):
    from huggingface_hub import hf_hub_download

    os.makedirs(out_dir, exist_ok=True)
    for name, expected in spec["files"].items():
        path = retry(lambda n=name: hf_hub_download(spec["repo"], n, revision=spec["revision"], local_dir=out_dir))
        actual = sha256_file(path)
        if actual != expected:
            raise SystemExit(f"{name}: sha256 {actual} does not match the manifest")
    cache = os.path.join(out_dir, ".cache")
    if os.path.isdir(cache):
        import shutil

        shutil.rmtree(cache)


def iter_documents(spec, start, stop):
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    path = f"datasets/{spec['repo']}@{spec['revision']}/{spec['file']}"
    with fs.open(path, "rb") as handle:
        parquet = pq.ParquetFile(handle)
        seen = 0
        for group in range(parquet.num_row_groups):
            rows = parquet.metadata.row_group(group).num_rows
            if seen + rows <= start:
                seen += rows
                continue
            if seen >= stop:
                return
            texts = parquet.read_row_group(group, columns=["text"]).column("text").to_pylist()
            for offset, text in enumerate(texts):
                index = seen + offset
                if start <= index < stop:
                    yield text
            seen += rows


def build_split(spec, split, tokenizer, out_path):
    def _collect():
        tokens = []
        total = 0
        for text in iter_documents(spec, split["doc_start"], split["doc_stop"]):
            ids = [EOT] + tokenizer.encode(text).ids
            tokens.append(np.asarray(ids, dtype=np.uint16))
            total += len(ids)
        return tokens, total

    tokens, total = retry(_collect)
    if total < split["tokens"]:
        raise SystemExit(f"{out_path}: only {total} tokens, need {split['tokens']}")
    data = np.concatenate(tokens)[: split["tokens"]]
    data.tofile(out_path)
    actual = sha256_file(out_path)
    print(f"{os.path.basename(out_path)}: {len(data)} tokens from {total}, sha256 {actual}", flush=True)
    if split.get("sha256") and actual != split["sha256"]:
        raise SystemExit(f"{out_path}: sha256 {actual} does not match the manifest")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--teacher-dir", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--skip-teacher-weights", action="store_true", help="fetch only the tokenizer (for dry runs)")
    args = parser.parse_args()
    with open(args.manifest) as handle:
        manifest = json.load(handle)
    teacher = dict(manifest["teacher"])
    if args.skip_teacher_weights:
        teacher["files"] = {k: v for k, v in teacher["files"].items() if k != "model.safetensors"}
    fetch_teacher(teacher, args.teacher_dir)
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(os.path.join(args.teacher_dir, "tokenizer.json"))
    os.makedirs(args.data_dir, exist_ok=True)
    for name, split in manifest["data"]["splits"].items():
        build_split(manifest["data"], split, tokenizer, os.path.join(args.data_dir, f"{name}.bin"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
