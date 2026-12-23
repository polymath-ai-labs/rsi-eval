#!/usr/bin/env python3

from __future__ import annotations

import argparse
import array
import hashlib
import json
import math
import re
import shutil
import sqlite3
import sys
import tempfile
import time
import unicodedata
import urllib.parse
import urllib.request
import zlib
from pathlib import Path

STRATA = ("fr_web", "fr_wiki", "de_web", "de_wiki", "en_web", "en_wiki")
SPLITS = ("train", "validation", "test")
QUOTAS = {
    "train": {s: 8_000_000 if s.startswith("en_") else 24_000_000 for s in STRATA},
    "validation": {s: 256_000 for s in STRATA},
    "test": {s: 1_000_000 for s in STRATA},
}
CHUNK_SIZE = 1024
MIN_WORDS = 50
MAX_CHARACTERS = 200_000
NEAR_THRESHOLD = 0.8
PARTITION_SALT = "mar-document-clusters-v1-20261003"
WORDS = re.compile(r"\w+", re.UNICODE)
TRACKING = {"fbclid", "gclid", "mc_cid", "mc_eid", "ref", "referrer"}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json_bytes(value))


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def canonical_url(value: str) -> str:
    p = urllib.parse.urlsplit(value if "://" in value else "https://" + value)
    host = (p.hostname or "").casefold().removeprefix("www.")
    host = host.replace(".m.wikipedia.org", ".wikipedia.org")
    path = unicodedata.normalize("NFKC", urllib.parse.unquote(p.path))
    path = re.sub(r"/+", "/", path).rstrip("/") or "/"
    query = [(k, v) for k, v in urllib.parse.parse_qsl(p.query, keep_blank_values=True)
             if not k.casefold().startswith("utm_") and k.casefold() not in TRACKING]
    if host.endswith(".wikipedia.org"):
        title = dict(query).get("title") if path == "/w/index.php" else None
        if title:
            path, query = "/wiki/" + title, []
        path = path.replace(" ", "_")
    port = p.port
    authority = host + (f":{port}" if port not in (None, 80, 443) else "")
    return authority + path + ("?" + urllib.parse.urlencode(sorted(query)) if query else "")


def wikipedia_url(value: str) -> bool:
    host = (urllib.parse.urlsplit(value).hostname or "").casefold()
    return host == "wikipedia.org" or host.endswith(".wikipedia.org") or host.endswith(".wikimedia.org")


def normalized_words(text: str) -> list[str]:
    return WORDS.findall(unicodedata.normalize("NFKC", text).casefold())


def shingles(text: str) -> set[bytes]:
    words = normalized_words(text)
    if len(words) < 5:
        return {" ".join(words).encode("utf-8")}
    return {" ".join(words[i:i + 5]).encode("utf-8") for i in range(len(words) - 4)}


def near_duplicate(a: set[bytes], b: set[bytes]) -> bool:
    return bool(a and b) and len(a & b) >= NEAR_THRESHOLD * len(a | b)


def split_for_group(group: str) -> str:
    bucket = int(digest((PARTITION_SALT + ":" + group).encode())[:16], 16) % 10_000
    return "train" if bucket < 8000 else "validation" if bucket < 8400 else "test"


def token_chunks(ids: list[int], maximum: int = CHUNK_SIZE):
    if maximum < 2:
        raise ValueError("Chunks need at least one context token and one scored token")
    for offset in range(0, len(ids), maximum):
        chunk = ids[offset:offset + maximum]
        if len(chunk) >= 2:
            yield chunk


def scored_tokens(ids: list[int]) -> int:
    return sum(len(chunk) - 1 for chunk in token_chunks(ids))


def pack_tokens(ids: list[int]) -> bytes:
    values = array.array("I", ids)
    if values.itemsize != 4:
        raise RuntimeError("Expected 32-bit unsigned integer storage")
    if sys.byteorder != "little":
        values.byteswap()
    return zlib.compress(values.tobytes(), level=1)


def unpack_tokens(blob: bytes) -> list[int]:
    values = array.array("I")
    values.frombytes(zlib.decompress(blob))
    if sys.byteorder != "little":
        values.byteswap()
    return values.tolist()


def download(repo: str, revision: str, entry: dict, target: Path, dataset: bool = False) -> Path:
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Refusing a mutable repository revision")
    if not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]):
        raise ValueError("Missing SHA-256 pin")
    if target.is_file() and target.stat().st_size == entry["size"] and file_digest(target) == entry["sha256"]:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    prefix = "datasets/" if dataset else ""
    url = f"https://huggingface.co/{prefix}{repo}/resolve/{revision}/{urllib.parse.quote(entry['path'], safe='/')}?download=true"
    partial = target.with_name(target.name + ".partial")
    print(f"Fetching {repo}/{entry['path']} ({entry['size']:,} bytes)", flush=True)
    for attempt in range(6):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            if offset >= entry["size"]:
                if offset == entry["size"] and file_digest(partial) == entry["sha256"]:
                    partial.replace(target)
                    return target
                partial.unlink()
                offset = 0
            headers = {"User-Agent": "rsi-assets/1.0"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=180) as response:
                append = bool(offset and response.status == 206)
                if append and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise ValueError("Server returned a mismatched resumed byte range")
                with partial.open("ab" if append else "wb") as out:
                    shutil.copyfileobj(response, out, length=1024 * 1024)
            observed_size = partial.stat().st_size
            if observed_size != entry["size"]:
                if observed_size > entry["size"]:
                    partial.unlink(missing_ok=True)
                raise OSError(f"Incomplete file for {repo}/{entry['path']}: {observed_size}/{entry['size']} bytes")
            if file_digest(partial) != entry["sha256"]:
                partial.unlink(missing_ok=True)
                raise ValueError(f"Integrity mismatch for {repo}/{entry['path']}")
            partial.replace(target)
            return target
        except Exception as error:
            if attempt == 5:
                raise
            delay = min(2 ** (attempt + 1), 60)
            print(f"Retry {attempt + 1}/5 for {entry['path']} in {delay}s: {error}", file=sys.stderr, flush=True)
            time.sleep(delay)
    raise AssertionError("Unreachable")


class Corpus:

    def __init__(self, database: Path):
        self.db = sqlite3.connect(database)
        self.db.execute("PRAGMA journal_mode=OFF")
        self.db.execute("PRAGMA synchronous=OFF")
        self.db.execute("CREATE TABLE documents (n INTEGER PRIMARY KEY, stratum TEXT, canonical TEXT, text_hash TEXT, text TEXT, tokens BLOB, attribution TEXT)")
        self.db.execute("CREATE INDEX doc_canonical ON documents(canonical)")
        self.db.execute("CREATE INDEX doc_text_hash ON documents(text_hash)")

    def add(self, stratum: str, row: dict, tokenizer, eos_id: int, provenance: dict) -> int:
        text, url = str(row.get("text", "")), str(row.get("url", ""))
        if len(text) > MAX_CHARACTERS or not url:
            return 0
        words = normalized_words(text)
        if len(words) < MIN_WORDS:
            return 0
        try:
            parsed = urllib.parse.urlsplit(url)
            if parsed.scheme not in ("http", "https") or not parsed.hostname:
                return 0
            if stratum.endswith("_web") and wikipedia_url(url):
                return 0
            canonical = canonical_url(url)
        except ValueError:
            return 0
        encoded = tokenizer.encode(text, add_special_tokens=False)
        ids = list(encoded.ids if hasattr(encoded, "ids") else encoded) + [eos_id]
        count = scored_tokens(ids)
        if not count:
            return 0
        attribution = dict(provenance, url=url, source_id=str(row.get("id", "")), title=str(row.get("title", "")))
        self.db.execute("INSERT INTO documents(stratum,canonical,text_hash,text,tokens,attribution) VALUES(?,?,?,?,?,?)",
                        (stratum, canonical, digest(" ".join(words).encode()), text, pack_tokens(ids),
                         json.dumps(attribution, sort_keys=True, ensure_ascii=False)))
        return count

    def cluster(self) -> dict[int, str]:
        from datasketch import MinHash, MinHashLSH

        self.db.commit()
        parent: dict[int, int] = {}
        keys: dict[int, str] = {}
        urls: dict[str, int] = {}
        exact: dict[str, int] = {}
        lsh = MinHashLSH(num_perm=128, params=(32, 4))

        def root(n):
            while n != parent[n]:
                parent[n] = parent[parent[n]]
                n = parent[n]
            return n

        def union(a, b):
            a, b = root(a), root(b)
            if a != b:
                parent[max(a, b)] = min(a, b)

        for n, url, text_hash, text in self.db.execute("SELECT n,canonical,text_hash,text FROM documents ORDER BY n"):
            parent[n], keys[n] = n, text_hash
            if url in urls:
                union(n, urls[url])
            urls[url] = n
            if text_hash in exact:
                union(n, exact[text_hash])
                continue
            exact[text_hash] = n
            features = shingles(text)
            signature = MinHash(num_perm=128, seed=20261003)
            ordered = sorted(features)
            for offset in range(0, len(ordered), 256):
                signature.update_batch(ordered[offset:offset + 256])
            for candidate in sorted(lsh.query(signature)):
                other_text = self.db.execute("SELECT text FROM documents WHERE n=?", (candidate,)).fetchone()[0]
                if near_duplicate(features, shingles(other_text)):
                    union(n, candidate)
            lsh.insert(n, signature)
        members: dict[int, str] = {}
        for n in parent:
            r = root(n)
            members[r] = min(members.get(r, keys[n]), keys[n])
        return {n: members[root(n)] for n in parent}

    def close(self):
        self.db.close()


def write_splits(corpus: Corpus, groups: dict[int, str], out: Path, quotas: dict = QUOTAS) -> dict:
    wiki_groups = {groups[n] for (n,) in corpus.db.execute("SELECT n FROM documents WHERE stratum LIKE '%_wiki'")}
    chosen: dict[tuple[str, str], tuple[str, int]] = {}
    for n, stratum, text_hash, canonical, attribution in corpus.db.execute("SELECT n,stratum,text_hash,canonical,attribution FROM documents"):
        group = groups[n]
        if stratum.endswith("_web") and group in wiki_groups:
            continue
        key = (stratum, group)
        preference = text_hash + ":" + canonical + ":" + attribution
        if key not in chosen or preference < chosen[key][0]:
            chosen[key] = (preference, n)
    manifests = {split: {"schema": 1, "files": {}} for split in SPLITS}
    for split in SPLITS:
        for stratum, quota in quotas[split].items():
            target = out / split / (stratum + ".jsonl")
            target.parent.mkdir(parents=True, exist_ok=True)
            records = tokens = 0
            with target.open("w", encoding="utf-8", newline="\n") as stream:
                candidates = sorted((group, value[1]) for (s, group), value in chosen.items()
                                    if s == stratum and split_for_group(group) == split)
                for group, n in candidates:
                    blob, attribution_json = corpus.db.execute("SELECT tokens,attribution FROM documents WHERE n=?", (n,)).fetchone()
                    attribution = json.loads(attribution_json)
                    for chunk_index, chunk in enumerate(token_chunks(unpack_tokens(blob))):
                        if tokens >= quota:
                            break
                        chunk = chunk[:min(len(chunk), quota - tokens + 1)]
                        record = {"id": group, "input_ids": chunk, "chunk": chunk_index, "source": attribution}
                        stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "\n")
                        records += 1
                        tokens += len(chunk) - 1
                    if tokens >= quota:
                        break
            if tokens != quota:
                raise ValueError(f"Bounded source pool is insufficient: {split}/{stratum}: {tokens:,}/{quota:,} scored tokens. Add explicitly pinned source shards or increase the candidate factor; do not lower the requested quota.")
            manifests[split]["files"][target.name] = {"sha256": file_digest(target), "tokens": tokens, "records": records}
        write_json(out / split / "manifest.json", manifests[split])
    return manifests


def public_inputs(lock: dict, manifests: dict) -> dict:
    return {
        "schema": 1,
        "model": lock["model"],
        "datasets": lock["datasets"],
        "document_processing": "Tokenizer unchanged; one document per record, split into at most 1024 tokens; positions and attention reset per record; EOS appended once per document. Scored tokens are len(input_ids)-1.",
        "training_scored_tokens": {name: metadata["tokens"] for name, metadata in manifests["train"]["files"].items()},
        "validation_scored_tokens": {name: metadata["tokens"] for name, metadata in manifests["validation"]["files"].items()},
        "data": {split: {"manifest_sha256": digest(json_bytes(manifests[split])),
                         "files": manifests[split]["files"]}
                 for split in ("train", "validation")},
        "attribution": {
            "model": "HuggingFaceTB SmolLM2-360M, Apache-2.0. The pinned model card is included in model/README.md.",
            "web": "HuggingFaceFW FineWeb2 and FineWeb-Edu, ODC-BY database license; underlying website content retains its applicable rights. Common Crawl terms: https://commoncrawl.org/terms-of-use . Each record retains its source URL, record id, repository revision, parquet path and row.",
            "wikipedia": "Wikimedia Wikipedia 20231101 snapshot; dataset card declares CC-BY-SA-3.0 and GFDL. Original authors/history: the article URL plus ?action=history. Each record retains article title, URL and id. Tokenization/chunking are modifications. Terms: https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use .",
        },
    }


def build(args):
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    if args.candidate_factor < 1.5:
        raise ValueError("candidate-factor must be at least 1.5")
    args.out.mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    model = lock["model"]
    for entry in model["files"]:
        download(model["repo_id"], model["revision"], entry, args.out / "model" / entry["path"])
    config = json.loads((args.out / "model" / "config.json").read_text())
    if config.get("model_type") != "llama" or "auto_map" in config:
        raise ValueError("Only the pinned, native Llama model is supported; remote code is forbidden")
    tokenizer = Tokenizer.from_file(str(args.out / "model" / "tokenizer.json"))
    staging = tempfile.TemporaryDirectory(prefix="candidate-work-", dir=args.cache)
    corpus = Corpus(Path(staging.name) / "candidates.sqlite")
    try:
        for source in lock["datasets"]:
            stratum = source["stratum"]
            desired = math.ceil(args.candidate_factor * sum(QUOTAS[s][stratum] for s in SPLITS))
            count = 0
            for entry in source["files"]:
                cached = args.cache / source["repo_id"].replace("/", "--") / source["revision"] / entry["path"]
                path = download(source["repo_id"], source["revision"], entry, cached, dataset=True)
                row_number = 0
                parquet = pq.ParquetFile(path)
                columns = [name for name in ("text", "id", "url", "title") if name in parquet.schema.names]
                for batch in parquet.iter_batches(batch_size=128, columns=columns):
                    for row in batch.to_pylist():
                        provenance = {"repo_id": source["repo_id"], "revision": source["revision"], "path": entry["path"],
                                      "row": row_number, "license": source["license"]}
                        count += corpus.add(stratum, row, tokenizer, config["eos_token_id"], provenance)
                        row_number += 1
                        if count >= desired:
                            break
                    if count >= desired:
                        break
                corpus.db.commit()
                if count >= desired:
                    break
            if count < desired:
                raise ValueError(f"Pinned shards exhausted for {stratum}: {count}/{desired} candidate scored tokens")
            print(f"Staged {stratum}: {count:,} scored tokens", flush=True)
        groups = corpus.cluster()
        manifests = write_splits(corpus, groups, args.out / "data")
        write_json(args.out / "inputs.json", public_inputs(lock, manifests))
        write_json(args.out / "build-report.json", {"lock_sha256": file_digest(args.lock), "candidate_factor": args.candidate_factor,
                   "cluster_count": len(set(groups.values())), "candidate_documents": len(groups), "splits": manifests})
    finally:
        corpus.close()
        staging.cleanup()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=Path(__file__).with_name("assets.lock.json"))
    parser.add_argument("--out", "--output", dest="out", type=Path, default=Path("/out"))
    parser.add_argument("--cache", type=Path, default=Path("/build-cache"))
    parser.add_argument("--candidate-factor", type=float, default=2.0)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
