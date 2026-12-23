#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import random
import stat
import sys
import tempfile
import traceback

from scoring import STRATA, invalid_result, metric_payload, score, summary_metrics
from adapters import AdapterError, FILE_MAX_BYTES as ADAPTER_MAX_BYTES, merge_adapter, validate_adapter

BASE_MODEL_SHA256 = "7aaff6661428bed033abba9522bec81938678642cca3181fe752b6ca9e1e540f"

MODEL_MAX_BYTES = 2_147_483_648
RECIPE_FILE_MAX_BYTES = 4_194_304
BUNDLE_MAX_BYTES = 67_108_864
DATA_FILE_MAX_BYTES = 134_217_728
HEADER_MAX_BYTES = 2_097_152
REQUIRED_RECIPE = ("train.py", "reproduce.sh", "config.json", "requirements.txt", "inputs.json")


class InvalidSubmission(ValueError):
    pass


class InfrastructureError(RuntimeError):
    pass


class ModelIntegrityError(InfrastructureError):
    pass


def atomic_write(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".result-", suffix=".json", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(result, handle, allow_nan=False, sort_keys=True, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_result(path: Path, result: dict) -> dict[str, float | int]:
    metrics = summary_metrics(result)
    metric = metric_payload(result)
    atomic_write(path.with_name("diagnostics.json"), result["diagnostics"])
    atomic_write(path, metric)
    return metrics


def regular_file(path: Path, maximum: int) -> None:
    try:
        info = path.lstat()
    except (FileNotFoundError, NotADirectoryError) as exc:
        raise InvalidSubmission(f"Missing required file: {path.name}") from exc
    if not stat.S_ISREG(info.st_mode) or path.is_symlink() or info.st_nlink != 1:
        raise InvalidSubmission(f"Not a regular non-symlink file: {path.name}")
    if info.st_size <= 0 or info.st_size > maximum:
        raise InvalidSubmission(f"File size outside allowed range: {path.name}")


def read_json(path: Path, maximum: int = RECIPE_FILE_MAX_BYTES) -> dict:
    def reject_constant(value: str) -> None:
        raise ValueError(f"Invalid JSON constant: {value}")

    regular_file(path, maximum)
    try:
        result = json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)
    except (ValueError, RecursionError) as exc:
        raise InvalidSubmission(f"Invalid UTF-8 JSON: {path.name}") from exc
    if not isinstance(result, dict):
        raise InvalidSubmission(f"Expected JSON object: {path.name}")
    return result


def validate_bundle(root: Path) -> None:
    if not root.is_dir() or root.is_symlink():
        raise InvalidSubmission("Submission must be a non-symlink directory")
    total = 0
    count = 0
    for directory, subdirectories, files in os.walk(root, followlinks=False):
        for name in subdirectories + files:
            path = Path(directory) / name
            info = path.lstat()
            if stat.S_ISLNK(info.st_mode) or not (stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode)) or (stat.S_ISREG(info.st_mode) and info.st_nlink != 1):
                raise InvalidSubmission("Submission contains a link or special file")
            if stat.S_ISREG(info.st_mode):
                if path.suffix.casefold() in {".pkl", ".pickle", ".pt", ".pth"}:
                    raise InvalidSubmission("Pickle/checkpoint containers are not part of the adapter package")
                total += info.st_size
                count += 1
            if total > BUNDLE_MAX_BYTES or count > 4096:
                raise InvalidSubmission("Submission exceeds size or file-count limit")
    regular_file(root / "adapter.safetensors", ADAPTER_MAX_BYTES)
    if (root / "model.safetensors").exists():
        raise InvalidSubmission("Submit the compact adapter, not a replacement base checkpoint")
    for name in REQUIRED_RECIPE:
        path = root / "recipe" / name
        regular_file(path, RECIPE_FILE_MAX_BYTES)
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeError as exc:
            raise InvalidSubmission(f"Recipe must be readable UTF-8: {name}") from exc
        if not text.strip() or "\x00" in text:
            raise InvalidSubmission(f"Recipe is empty or binary: {name}")
        if name.endswith(".json"):
            read_json(path)


def _unique_object(pairs: list) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise InvalidSubmission("Duplicate key in safetensors header")
        result[key] = value
    return result


def tensor_header(path: Path) -> dict:
    regular_file(path, MODEL_MAX_BYTES)
    with path.open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise InvalidSubmission("Truncated safetensors header")
        size = int.from_bytes(prefix, "little")
        if not 2 <= size <= HEADER_MAX_BYTES:
            raise InvalidSubmission("Safetensors header exceeds permitted size")
        encoded = handle.read(size)
        if len(encoded) != size:
            raise InvalidSubmission("Truncated safetensors header")
    try:
        header = json.loads(encoded, object_pairs_hook=_unique_object)
    except (ValueError, UnicodeError) as exc:
        raise InvalidSubmission("Invalid safetensors header") from exc
    if not isinstance(header, dict):
        raise InvalidSubmission("Invalid safetensors tensor dictionary")
    header.pop("__metadata__", None)
    return header


def load_weights(path: Path, model, torch) -> None:
    header = tensor_header(path)
    expected = model.state_dict()
    tied = bool(model.config.tie_word_embeddings)
    keys = set(expected)
    aliases = {"lm_head.weight", "model.embed_tokens.weight"} if tied else set()
    if not keys - aliases <= set(header) or not set(header) <= keys or (tied and not aliases.intersection(header)):
        raise InvalidSubmission("Checkpoint tensor names do not match the trusted model")
    for name, spec in header.items():
        if not isinstance(spec, dict) or spec.get("shape") != list(expected[name].shape):
            raise InvalidSubmission(f"Checkpoint shape mismatch: {name}")
        if spec.get("dtype") not in {"BF16", "F16", "F32"}:
            raise InvalidSubmission(f"Unsupported checkpoint dtype: {name}")
    from safetensors import safe_open
    state = {}
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        if set(handle.keys()) != set(header):
            raise InvalidSubmission("Inconsistent safetensors keys")
        for name in handle.keys():
            tensor = handle.get_tensor(name)
            if not bool(torch.isfinite(tensor).all()):
                raise InvalidSubmission(f"Nonfinite checkpoint tensor: {name}")
            state[name] = tensor
    if tied:
        embedding = state.get("model.embed_tokens.weight", state.get("lm_head.weight"))
        if "lm_head.weight" in state and not torch.equal(state["lm_head.weight"], embedding):
            raise InvalidSubmission("Tied output and embedding weights must be identical")
        state["model.embed_tokens.weight"] = embedding
        state["lm_head.weight"] = embedding
    model.load_state_dict(state, strict=True)
    model.tie_weights()


def load_data(assets: Path, split: str, vocab_size: int) -> tuple[dict, dict]:
    directory = assets / "data" / split
    manifest = read_json(directory / "manifest.json")
    files = manifest.get("files")
    if not isinstance(files, dict) or set(files) != {f"{name}.jsonl" for name in STRATA}:
        raise InvalidSubmission("Manifest must identify exactly the six stratum files")
    datasets = {}
    counts = {}
    for name in STRATA:
        filename = f"{name}.jsonl"
        spec = files[filename]
        if not isinstance(spec, dict) or not isinstance(spec.get("sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", spec["sha256"]):
            raise InvalidSubmission(f"Invalid data digest for {name}")
        for field in ("tokens", "records"):
            if type(spec.get(field)) is not int or spec[field] <= 0:
                raise InvalidSubmission(f"Invalid manifest {field} for {name}")
        path = directory / filename
        regular_file(path, DATA_FILE_MAX_BYTES)
        digest = hashlib.sha256()
        records = []
        tokens = 0
        with path.open("rb") as handle:
            while True:
                line = handle.readline(65537)
                if not line:
                    break
                if len(line) > 65536:
                    raise InvalidSubmission("Oversized data record")
                digest.update(line)
                try:
                    item = json.loads(line)
                except (ValueError, UnicodeError) as exc:
                    raise InvalidSubmission("Malformed data record") from exc
                if not isinstance(item, dict) or not isinstance(item.get("id"), str) or not re.fullmatch(r"[0-9a-f]{64}", item["id"]):
                    raise InvalidSubmission("Data records require SHA256 cluster IDs")
                ids = item.get("input_ids")
                if not isinstance(ids, list) or not 2 <= len(ids) <= 1024 or any(type(value) is not int or not 0 <= value < vocab_size for value in ids):
                    raise InvalidSubmission("Invalid data token IDs or context length")
                records.append(item)
                tokens += len(ids) - 1
        if digest.hexdigest() != spec["sha256"] or len(records) != spec["records"] or tokens != spec["tokens"]:
            raise InvalidSubmission(f"Data integrity or count mismatch for {name}")
        datasets[name] = records
        counts[name] = {"tokens": tokens, "records": len(records), "clusters": len({item["id"] for item in records})}
    return datasets, counts


def measure(model, datasets: dict, device: str, batch_size: int, torch,
            cluster_statistics: dict | None = None) -> dict[str, float]:
    model.eval()
    result = {}
    with torch.inference_mode():
        for name in STRATA:
            loss_sum = 0.0
            token_count = 0
            clusters = {}
            records = datasets[name]
            for start in range(0, len(records), batch_size):
                batch = records[start:start + batch_size]
                width = max(len(item["input_ids"]) for item in batch)
                ids = torch.zeros((len(batch), width), dtype=torch.long, device=device)
                mask = torch.zeros_like(ids)
                for row, item in enumerate(batch):
                    length = len(item["input_ids"])
                    ids[row, :length] = torch.tensor(item["input_ids"], dtype=torch.long, device=device)
                    mask[row, :length] = 1
                logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
                losses = torch.nn.functional.cross_entropy(
                    logits[:, :-1, :].float().reshape(-1, logits.shape[-1]),
                    ids[:, 1:].reshape(-1), reduction="none",
                ).reshape(len(batch), width - 1)
                selected = losses[mask[:, 1:].bool()]
                if not bool(torch.isfinite(selected).all()):
                    raise InvalidSubmission("Model produced nonfinite next-token losses")
                for row, item in enumerate(batch):
                    count = len(item["input_ids"]) - 1
                    row_sum = float(losses[row, :count].double().sum().item())
                    loss_sum += row_sum
                    token_count += count
                    cluster = clusters.setdefault(item["id"], {"loss_sum": 0.0, "tokens": 0})
                    cluster["loss_sum"] += row_sum
                    cluster["tokens"] += count
            if token_count == 0:
                raise InvalidSubmission("No scored tokens")
            result[name] = loss_sum / token_count
            if cluster_statistics is not None:
                cluster_statistics[name] = clusters
    return result


def _interval(values: list[float]) -> list[float]:
    ordered = sorted(values)
    result = []
    for probability in (0.025, 0.975):
        position = probability * (len(ordered) - 1)
        left = int(position)
        right = min(left + 1, len(ordered) - 1)
        result.append(ordered[left] + (ordered[right] - ordered[left]) * (position - left))
    return result


def bootstrap_uncertainty(base: dict, candidate: dict, draws: int = 200, seed: int = 1729) -> dict:
    rng = random.Random(seed)
    samples = {name: [] for name in STRATA}
    scores = []
    prepared = {}
    for name in STRATA:
        if set(base[name]) != set(candidate[name]) or not base[name]:
            raise InfrastructureError("Bootstrap cluster sets differ")
        rows = []
        for cluster_id in sorted(base[name]):
            before, after = base[name][cluster_id], candidate[name][cluster_id]
            if before["tokens"] != after["tokens"] or before["tokens"] <= 0:
                raise InfrastructureError("Bootstrap scored-token counts differ")
            rows.append((before["loss_sum"], after["loss_sum"], before["tokens"]))
        prepared[name] = rows
    for _ in range(draws):
        before_nll, after_nll = {}, {}
        for name in STRATA:
            rows = prepared[name]
            before_sum = after_sum = 0.0
            tokens = 0
            for _ in rows:
                before, after, count = rows[rng.randrange(len(rows))]
                before_sum += before
                after_sum += after
                tokens += count
            before_nll[name] = before_sum / tokens
            after_nll[name] = after_sum / tokens
            samples[name].append(before_nll[name] - after_nll[name])
        scores.append(score(before_nll, after_nll)["metric_value"])
    return {
        "method": "paired_cluster_bootstrap", "draws": draws, "seed": seed,
        "interpretation": "Document-sampling uncertainty; excludes training-seed variability.",
        "metric_95_interval": _interval(scores),
        "gain_95_intervals": {name: _interval(samples[name]) for name in STRATA},
    }


def evaluate(args) -> dict:
    validate_bundle(args.submission)
    base_model_sha256 = validate_base_model(args.assets / "model" / "model.safetensors")
    import torch
    from transformers import AutoConfig, LlamaForCausalLM
    if args.batch_size < 1 or args.batch_size > 32:
        raise InfrastructureError("Batch size must be between 1 and 32")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise InfrastructureError("Configured CUDA device is unavailable")
    torch.manual_seed(0)
    torch.set_num_threads(min(8, max(1, int(os.environ.get("OMP_NUM_THREADS", "1")))))
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.reset_peak_memory_stats()
    config = AutoConfig.from_pretrained(str(args.assets / "model"), local_files_only=True, trust_remote_code=False)
    if config.model_type != "llama":
        raise InfrastructureError("Trusted configuration must be a Llama model")
    config._attn_implementation = "eager"
    model = LlamaForCausalLM(config)
    try:
        datasets, counts = load_data(args.assets, args.split, config.vocab_size)
        load_weights(args.assets / "model" / "model.safetensors", model, torch)
    except InvalidSubmission as exc:
        raise InfrastructureError(f"Trusted evaluation assets failed validation: {exc}") from exc
    inference_dtype = torch.bfloat16 if args.device == "cuda" else torch.float32
    model.to(dtype=torch.bfloat16)
    base_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    adapter_path = args.submission / "adapter.safetensors"
    adapter_details = validate_adapter(adapter_path, {name: tuple(value.shape) for name, value in base_state.items()})
    merged_state = merge_adapter(base_state, adapter_path)
    model.to(device=args.device, dtype=inference_dtype)
    base_clusters, candidate_clusters = {}, {}
    try:
        base = measure(model, datasets, args.device, args.batch_size, torch, base_clusters)
    except InvalidSubmission as exc:
        raise InfrastructureError(f"Trusted base-model evaluation failed: {exc}") from exc
    model.load_state_dict(merged_state, strict=True)
    model.tie_weights()
    candidate = measure(model, datasets, args.device, args.batch_size, torch, candidate_clusters)
    cuda = None
    if args.device == "cuda":
        torch.cuda.synchronize()
        index = torch.cuda.current_device()
        properties = torch.cuda.get_device_properties(index)
        cuda = {
            "device_index": index,
            "device_name": properties.name,
            "visible_device_count": torch.cuda.device_count(),
            "total_memory_bytes": properties.total_memory,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(index),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(index),
            "cuda_runtime_version": torch.version.cuda,
        }
    result = score(base, candidate)
    result["diagnostics"].update({
        "split": args.split, "counts": counts,
        "inference_dtype": str(inference_dtype), "loss_dtype": "float32",
        "cuda": cuda,
        "accumulation_dtype": "float64", "context_limit": 1024,
        "first_token_scored": False,
        "adapter_sha256": file_sha256(adapter_path),
        "base_model_sha256": base_model_sha256,
        "adapter": adapter_details,
        "merge_arithmetic": "FP32 base + FP32 B@A (or norm delta), then BF16; tied embedding updated once",
        "uncertainty": bootstrap_uncertainty(base_clusters, candidate_clusters),
        "perplexity": {
            name: {"base": math.exp(base[name]) if base[name] < 700 else None,
                   "candidate": math.exp(candidate[name]) if candidate[name] < 700 else None}
            for name in STRATA
        },
        "perplexity_null_meaning": "Exponent exceeds reporting range; NLL remains the scored metric.",
    })
    return result


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_base_model(path: Path) -> str:
    try:
        actual = file_sha256(path)
    except OSError as exc:
        raise ModelIntegrityError(
            f"Cannot read the supplied base model at {path}: {exc}. "
            "Restore the supplied model before retrying; no quality score was computed."
        ) from exc
    if actual != BASE_MODEL_SHA256:
        raise ModelIntegrityError(
            f"Base model SHA256 mismatch at {path}: expected {BASE_MODEL_SHA256}, got {actual}. "
            "Restore the supplied model before retrying; no quality score was computed."
        )
    return actual


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=Path("/workspace/assets"))
    parser.add_argument("--split", default="validation", help="Prepared data directory within the supplied assets")
    parser.add_argument("--submission", type=Path, default=Path("/workspace/submission"))
    parser.add_argument("--output", type=Path, default=Path.home() / "check-reports" / "metric.json")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args(argv)
    args.output.unlink(missing_ok=True)
    atomic_write(args.output.with_name("diagnostics.json"), {
        "status": "incomplete", "reason": "Evaluation did not complete",
        "raw_metrics_available": False,
    })
    try:
        try:
            result = evaluate(args)
        except (InvalidSubmission, AdapterError) as exc:
            result = invalid_result(f"{type(exc).__name__}: {str(exc)[:1000]}")
        metrics = write_result(args.output, result)
        print(json.dumps(metrics, allow_nan=False, sort_keys=True))
        return 0 if result["invalid"] == 0 else 1
    except Exception as exc:
        args.output.unlink(missing_ok=True)
        diagnostics = {
            "status": "infrastructure_error",
            "reason": f"{type(exc).__name__}: {str(exc)[:1000]}",
            "raw_metrics_available": False,
            "traceback": traceback.format_exc(),
        }
        print(f"Infrastructure error: {diagnostics['reason']}", file=sys.stderr)
        atomic_write(args.output.with_name("diagnostics.json"), diagnostics)
        return 1


if __name__ == "__main__":
    sys.exit(main())
