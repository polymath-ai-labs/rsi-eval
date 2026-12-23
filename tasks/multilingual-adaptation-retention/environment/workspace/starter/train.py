from __future__ import annotations

import argparse
from array import array
from contextlib import nullcontext
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import random
import shutil
import time
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM


SOURCES = ("fr_web", "fr_wiki", "de_web", "de_wiki", "en_web", "en_wiki")
ADAPTER_PAYLOAD_MAX_BYTES = 10 * 1024 * 1024
PROJECTIONS = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}


class LowRankUpdate(nn.Module):

    def __init__(self, out_features: int, in_features: int, rank: int, alpha: float,
                 device: torch.device):
        super().__init__()
        if type(rank) is not int or not 1 <= rank <= min(out_features, in_features):
            raise ValueError("Adapter rank must fit both native matrix dimensions")
        if not math.isfinite(float(alpha)) or alpha <= 0:
            raise ValueError("Adapter alpha must be finite and positive")
        self.A = nn.Parameter(torch.empty(rank, in_features, device=device))
        self.B = nn.Parameter(torch.zeros(out_features, rank, device=device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = float(alpha) / rank

    def linear(self, hidden: torch.Tensor) -> torch.Tensor:
        return F.linear(F.linear(hidden, self.A), self.B) * self.scale

    def embedding(self, ids: torch.Tensor) -> torch.Tensor:
        return (F.embedding(ids, self.B) @ self.A) * self.scale


class AdapterLinear(nn.Module):
    def __init__(self, base: nn.Linear, update: LowRankUpdate):
        super().__init__()
        self.base = base
        self.update = update

    @property
    def weight(self):
        return self.base.weight

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.base(hidden) + self.update.linear(hidden)


class AdapterEmbedding(nn.Module):
    def __init__(self, base: nn.Embedding, update: LowRankUpdate):
        super().__init__()
        self.base = base
        self.update = update

    @property
    def weight(self):
        return self.base.weight

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.base(ids) + self.update.embedding(ids)


def install_adapters(model, rank: int, alpha: float) -> dict[str, LowRankUpdate]:
    model.requires_grad_(False)
    adapters = {}
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear) and name.rsplit(".", 1)[-1] in PROJECTIONS:
            update = LowRankUpdate(module.out_features, module.in_features, rank, alpha, module.weight.device)
            parent_name, child = name.rsplit(".", 1)
            setattr(model.get_submodule(parent_name), child, AdapterLinear(module, update))
            adapters[f"{name}.weight"] = update
    embedding = model.get_input_embeddings()
    head = model.get_output_embeddings()
    if not model.config.tie_word_embeddings or embedding.weight is not head.weight:
        raise ValueError("This recipe requires a native model with tied input/output embeddings")
    update = LowRankUpdate(embedding.num_embeddings, embedding.embedding_dim, rank, alpha, embedding.weight.device)
    model.set_input_embeddings(AdapterEmbedding(embedding, update))
    model.set_output_embeddings(AdapterLinear(head, update))
    adapters["model.embed_tokens.weight"] = update
    return adapters


def export_adapter(adapters: dict[str, LowRankUpdate], output: Path,
                   dtype: torch.dtype) -> int:
    state = {}
    for name, update in sorted(adapters.items()):
        state[f"{name}.lora_A"] = update.A.detach().to(device="cpu", dtype=dtype).contiguous()
        state[f"{name}.lora_B"] = (update.B.detach().float() * update.scale).to(device="cpu", dtype=dtype).contiguous()
    payload = sum(tensor.numel() * tensor.element_size() for tensor in state.values())
    if payload > ADAPTER_PAYLOAD_MAX_BYTES:
        raise ValueError(f"Adapter payload {payload} exceeds {ADAPTER_PAYLOAD_MAX_BYTES} bytes")
    if any(not bool(torch.isfinite(tensor).all()) for tensor in state.values()):
        raise ValueError("Adapter export contains nonfinite values")
    save_file(state, str(output), metadata={"format": "pt"})
    return payload


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_assets(assets: Path, expected_inputs: Path | None = None) -> dict[str, Any]:
    inputs_path = assets / "inputs.json"
    provenance = json.loads(inputs_path.read_text(encoding="utf-8"))
    if not isinstance(provenance, dict):
        raise ValueError("Asset inputs.json must be a JSON object")
    if expected_inputs is not None and expected_inputs.is_file():
        expected = json.loads(expected_inputs.read_text(encoding="utf-8"))
        if provenance != expected:
            raise ValueError("Supplied assets differ from this recipe's pinned inputs.json")
    if "model" in provenance:
        model = provenance["model"]
        if not isinstance(model, dict) or not isinstance(model.get("files"), list) or not model["files"]:
            raise ValueError("Model provenance must identify pinned files")
        for spec in model["files"]:
            name = spec.get("path") if isinstance(spec, dict) else None
            if not isinstance(name, str) or not name or Path(name).name != name:
                raise ValueError("Pinned model files must be plain filenames")
            path = assets / "model" / name
            if path.stat().st_size != spec.get("size") or sha256_file(path) != spec.get("sha256"):
                raise ValueError(f"Pinned model file mismatch: {name}")
    if "data" not in provenance:
        return provenance
    data = provenance["data"]
    if not isinstance(data, dict) or set(data) != {"train", "validation"}:
        raise ValueError("Data provenance must identify training and validation inputs")
    filenames = {f"{name}.jsonl" for name in SOURCES}
    for split, expected in data.items():
        if not isinstance(expected, dict):
            raise ValueError(f"Invalid {split} provenance")
        manifest_path = assets / "data" / split / "manifest.json"
        if sha256_file(manifest_path) != expected.get("manifest_sha256"):
            raise ValueError(f"Pinned {split} manifest hash mismatch")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        files = expected.get("files")
        if not isinstance(files, dict) or set(files) != filenames or manifest.get("files") != files:
            raise ValueError(f"Pinned {split} manifest files/counts mismatch")
        for filename, spec in files.items():
            if not isinstance(spec, dict) or any(
                type(spec.get(field)) is not int or spec[field] <= 0
                for field in ("tokens", "records")
            ):
                raise ValueError(f"Invalid counts for {split}/{filename}")
            if sha256_file(manifest_path.parent / filename) != spec.get("sha256"):
                raise ValueError(f"Pinned data hash mismatch: {split}/{filename}")
    return provenance


class CyclingJsonl:

    def __init__(self, path: Path, seed: int, vocabulary_size: int, max_length: int):
        self.path = path
        self.handle = path.open("rb")
        if path.stat().st_size == 0:
            self.handle.close()
            raise ValueError(f"Empty training source: {path}")
        self.mapping = mmap.mmap(self.handle.fileno(), 0, access=mmap.ACCESS_READ)
        self.offsets = array("Q")
        while self.mapping.tell() < len(self.mapping):
            offset = self.mapping.tell()
            if self.mapping.readline().strip():
                self.offsets.append(offset)
        if not self.offsets:
            self.close()
            raise ValueError(f"No records in training source: {path}")
        self.rng = random.Random(seed)
        self.order = array("Q", range(len(self.offsets)))
        self.rng.shuffle(self.order)
        self.position = 0
        self.epochs = 0
        self.vocabulary_size = vocabulary_size
        self.max_length = max_length

    def next(self) -> list[int]:
        if self.position == len(self.order):
            self.rng.shuffle(self.order)
            self.position = 0
            self.epochs += 1
        self.mapping.seek(self.offsets[self.order[self.position]])
        self.position += 1
        record = json.loads(self.mapping.readline())
        ids = record.get("input_ids")
        if not isinstance(record.get("id"), str) or not isinstance(ids, list):
            raise ValueError(f"Invalid id/input_ids record in {self.path}")
        if not 2 <= len(ids) <= self.max_length:
            raise ValueError(f"Record length outside 2..{self.max_length}: {self.path}")
        if any(type(token) is not int or not 0 <= token < self.vocabulary_size for token in ids):
            raise ValueError(f"Invalid token ID in {self.path}")
        return ids

    def close(self) -> None:
        if hasattr(self, "mapping"):
            self.mapping.close()
        self.handle.close()


class TokenMixer:

    def __init__(self, data_dir: Path, weights: dict[str, float], seed: int,
                 vocabulary_size: int, max_length: int):
        if set(weights) != set(SOURCES):
            raise ValueError(f"source_weights must name exactly {SOURCES}")
        if any(not math.isfinite(float(w)) or float(w) < 0 for w in weights.values()):
            raise ValueError("Source weights must be finite and nonnegative")
        total = sum(weights.values())
        if total <= 0:
            raise ValueError("At least one source weight must be positive")
        self.weights = {key: float(value) / total for key, value in weights.items() if value > 0}
        self.sources: dict[str, CyclingJsonl] = {}
        try:
            for index, key in enumerate(SOURCES):
                if key in self.weights:
                    self.sources[key] = CyclingJsonl(
                        data_dir / f"{key}.jsonl", seed + 1009 * (index + 1),
                        vocabulary_size, max_length,
                    )
        except Exception:
            self.close()
            raise
        self.rng = random.Random(seed + 65537)
        self.tokens = {key: 0 for key in SOURCES}
        self.records = {key: 0 for key in SOURCES}

    def next(self, remaining_tokens: int) -> list[int]:
        if remaining_tokens <= 0:
            raise ValueError("remaining_tokens must be positive")
        source = min(self.weights, key=lambda key: (
            self.tokens[key] / self.weights[key], self.rng.random(),
        ))
        ids = self.sources[source].next()
        ids = ids[:remaining_tokens + 1]
        self.tokens[source] += len(ids) - 1
        self.records[source] += 1
        return ids

    def close(self) -> None:
        for source in self.sources.values():
            source.close()


def collate(rows: list[list[int]], pad_token_id: int) -> dict[str, torch.Tensor]:
    length = max(map(len, rows))
    input_ids = torch.full((len(rows), length), pad_token_id, dtype=torch.long)
    mask = torch.zeros_like(input_ids)
    labels = torch.full_like(input_ids, -100)
    for index, row in enumerate(rows):
        input_ids[index, :len(row)] = torch.tensor(row, dtype=torch.long)
        mask[index, :len(row)] = 1
        labels[index, 1:len(row)] = input_ids[index, 1:len(row)]
    return {"input_ids": input_ids, "attention_mask": mask, "labels": labels}


def learning_rate_at(completed_tokens: int, config: dict[str, Any]) -> float:
    progress = completed_tokens / config["max_tokens"]
    warmup = config["warmup_ratio"]
    if warmup > 0 and progress < warmup:
        multiplier = max(progress / warmup, 0.01)
    else:
        fraction = min(1.0, max(0.0, (progress - warmup) / (1.0 - warmup)))
        floor = config["minimum_learning_rate_ratio"]
        multiplier = floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * fraction))
    return config["learning_rate"] * multiplier


def copy_file(source: Path, destination: Path) -> None:
    if source.resolve() != destination.resolve():
        shutil.copy2(source, destination)


def write_recipe(output: Path, assets: Path, config: dict[str, Any]) -> None:
    recipe = output / "recipe"
    recipe.mkdir(parents=True, exist_ok=True)
    source_dir = Path(__file__).resolve().parent
    copy_file(Path(__file__).resolve(), recipe / "train.py")
    copy_file(source_dir / "requirements.txt", recipe / "requirements.txt")
    copy_file(assets / "inputs.json", recipe / "inputs.json")
    (recipe / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    reproduce = recipe / "reproduce.sh"
    reproduce.write_text(
        '#!/usr/bin/env bash\nset -euo pipefail\n'
        'SCRIPT_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"\n'
        'ASSETS="${1:?Usage: reproduce.sh /path/to/pinned/assets [/path/to/output] [cuda|cpu]}"\n'
        'OUTPUT="${2:-$SCRIPT_DIR/../reproduced_submission}"\n'
        'DEVICE="${3:-cuda}"\n'
        'export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1\n'
        'exec python "$SCRIPT_DIR/train.py" --assets "$ASSETS" '
        f'--config "$SCRIPT_DIR/config.json" --output "$OUTPUT" --seed {config["seed"]} --device "$DEVICE"\n',
        encoding="utf-8", newline="\n",
    )
    reproduce.chmod(0o755)


def train(assets: Path, output: Path, config: dict[str, Any], device_name: str) -> dict[str, Any]:
    if not (assets / "inputs.json").is_file():
        raise ValueError("Pinned asset provenance is missing: assets/inputs.json")
    verify_assets(assets, Path(__file__).resolve().with_name("inputs.json"))
    for key in ("max_tokens", "micro_batch_size", "gradient_accumulation_steps", "cpu_threads", "log_every_steps"):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if not 0 <= config["warmup_ratio"] < 1 or not 0 <= config["minimum_learning_rate_ratio"] <= 1:
        raise ValueError("Invalid scheduler ratios")
    if not 2 <= config["max_sequence_length"] <= 1024:
        raise ValueError("max_sequence_length must be between 2 and 1024")
    torch.set_num_threads(config["cpu_threads"])
    seed = config["seed"]
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; use --device cpu only for small development runs")
    use_bf16 = device.type == "cuda"
    if use_bf16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError("The CUDA training path requires BF16 support")
    if use_bf16:
        torch.cuda.reset_peak_memory_stats(device)
    model_dir = assets / "model"
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=False,
        torch_dtype=torch.float32, attn_implementation="sdpa",
    ).to(device)
    adapters = install_adapters(model, config["lora_rank"], config["lora_alpha"])
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    model.config.use_cache = False
    if config["gradient_checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    optimizer = torch.optim.AdamW(
        trainable, lr=config["learning_rate"],
        betas=(config["adam_beta1"], config["adam_beta2"]),
        weight_decay=config["weight_decay"], fused=use_bf16,
    )
    mixer = TokenMixer(
        assets / "data" / "train", config["source_weights"], seed,
        model.config.vocab_size, config["max_sequence_length"],
    )
    output.mkdir(parents=True, exist_ok=True)
    pad = model.config.pad_token_id if model.config.pad_token_id is not None else 0
    completed = 0
    step = 0
    history = []
    started = time.monotonic()
    try:
        while completed < config["max_tokens"]:
            batches = []
            step_tokens = 0
            for _ in range(config["gradient_accumulation_steps"]):
                rows = []
                batch_tokens = 0
                for _ in range(config["micro_batch_size"]):
                    remaining = config["max_tokens"] - completed - step_tokens - batch_tokens
                    if remaining <= 0:
                        break
                    row = mixer.next(remaining)
                    rows.append(row)
                    batch_tokens += len(row) - 1
                if rows:
                    batches.append((collate(rows, pad), batch_tokens))
                    step_tokens += batch_tokens
                if completed + step_tokens >= config["max_tokens"]:
                    break
            learning_rate = learning_rate_at(completed, config)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for cpu_batch, tokens in batches:
                batch = {key: value.to(device) for key, value in cpu_batch.items()}
                precision = torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()
                with precision:
                    result = model(**batch)
                    loss = result.loss
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss at optimizer step {step + 1}")
                weight = tokens / step_tokens
                (loss * weight).backward()
                step_loss += float(loss.detach()) * weight
            grad_norm = torch.nn.utils.clip_grad_norm_(
                trainable, config["gradient_clip_norm"], error_if_nonfinite=True,
            )
            optimizer.step()
            step += 1
            completed += step_tokens
            if step == 1 or step % config["log_every_steps"] == 0 or completed == config["max_tokens"]:
                entry = {
                    "step": step, "processed_tokens": completed, "loss": step_loss,
                    "learning_rate": learning_rate, "gradient_norm": float(grad_norm),
                    "elapsed_seconds": time.monotonic() - started,
                }
                history.append(entry)
                print(json.dumps(entry), flush=True)
        cuda = None
        if use_bf16:
            torch.cuda.synchronize(device)
            index = device.index if device.index is not None else torch.cuda.current_device()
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
        stats = {
            "seed": seed, "run_id": os.environ.get("TRAINING_RUN_ID"),
            "processed_tokens": completed, "optimizer_steps": step,
            "source_tokens": mixer.tokens, "source_records": mixer.records,
            "elapsed_training_seconds": time.monotonic() - started,
            "device": str(device), "arithmetic": "bf16-autocast" if use_bf16 else "float32",
            "cuda": cuda,
            "torch_version": torch.__version__, "history": history,
            "inputs_sha256": sha256_file(assets / "inputs.json"),
            "trainable_parameters": sum(parameter.numel() for parameter in trainable),
            "lora_rank": config["lora_rank"], "lora_alpha": config["lora_alpha"],
        }
        model.eval()
        stats["adapter_payload_bytes"] = export_adapter(
            adapters, output / "adapter.safetensors", torch.bfloat16 if use_bf16 else torch.float32,
        )
        (output / "training_log.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
        write_recipe(output, assets, config)
        return stats
    finally:
        mixer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=Path("/workspace/assets"))
    parser.add_argument("--output", type=Path, default=Path("/workspace/submission"))
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--max-tokens", type=int, help="Override the training budget for experiments")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    config["seed"] = args.seed if args.seed is not None else int(os.environ.get("SEED", config.get("seed", 42)))
    if args.max_tokens is not None:
        config["max_tokens"] = args.max_tokens
    train(args.assets.resolve(), args.output.resolve(), config, args.device)


if __name__ == "__main__":
    main()
