from __future__ import annotations

import json
import math
from pathlib import Path
import re
import stat

PAYLOAD_MAX_BYTES = 10 * 1024 * 1024
HEADER_MAX_BYTES = 2 * 1024 * 1024
FILE_MAX_BYTES = PAYLOAD_MAX_BYTES + HEADER_MAX_BYTES + 8
DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4}
EMBEDDING = "model.embed_tokens.weight"
HEAD = "lm_head.weight"
NORM = re.compile(r"model\.(?:norm|layers\.\d+\.(?:input_layernorm|post_attention_layernorm))\.weight\Z")


class AdapterError(ValueError):
    pass


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise AdapterError("Duplicate key in adapter header")
        result[key] = value
    return result


def _header(path: Path) -> tuple[dict, int, int]:
    path = Path(path)
    try:
        info = path.lstat()
    except OSError as exc:
        raise AdapterError(f"Cannot inspect adapter file: {exc}") from exc
    if not stat.S_ISREG(info.st_mode) or path.is_symlink() or info.st_nlink != 1:
        raise AdapterError("Adapter must be a regular file without links")
    if not 10 <= info.st_size <= FILE_MAX_BYTES:
        raise AdapterError("Adapter file exceeds its size limit or is truncated")
    try:
        with path.open("rb") as handle:
            size = int.from_bytes(handle.read(8), "little")
            if not 2 <= size <= HEADER_MAX_BYTES:
                raise AdapterError("Adapter header exceeds its size limit")
            raw = handle.read(size)
    except OSError as exc:
        raise AdapterError(f"Cannot read adapter file: {exc}") from exc
    if len(raw) != size:
        raise AdapterError("Truncated adapter header")
    try:
        header = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    except (ValueError, RecursionError) as exc:
        raise AdapterError("Invalid adapter header") from exc
    if not isinstance(header, dict):
        raise AdapterError("Adapter header must be an object")
    metadata = header.pop("__metadata__", {})
    if not isinstance(metadata, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in metadata.items()):
        raise AdapterError("Adapter metadata must contain only strings")
    if not header:
        raise AdapterError("Adapter must contain at least one update; zero-valued updates are allowed")
    return header, size, info.st_size


def validate_adapter(path: Path, expected_shapes: dict[str, tuple[int, ...]],
                     max_payload_bytes: int = PAYLOAD_MAX_BYTES) -> dict:
    if type(max_payload_bytes) is not int or not 0 <= max_payload_bytes <= PAYLOAD_MAX_BYTES:
        raise AdapterError("Invalid payload budget")
    header, header_bytes, file_bytes = _header(path)
    pairs, norms, spans = {}, [], []
    payload = 0
    for name, spec in header.items():
        if not isinstance(spec, dict) or set(spec) != {"shape", "dtype", "data_offsets"}:
            raise AdapterError(f"Invalid tensor descriptor: {name}")
        shape, dtype, offsets = spec["shape"], spec["dtype"], spec["data_offsets"]
        if (not isinstance(shape, list) or not 1 <= len(shape) <= 2
                or any(type(n) is not int or n <= 0 for n in shape)
                or not isinstance(dtype, str) or dtype not in DTYPE_BYTES):
            raise AdapterError(f"Invalid adapter shape or dtype: {name}")
        size = math.prod(shape) * DTYPE_BYTES[dtype]
        payload += size
        if payload > max_payload_bytes:
            raise AdapterError("Adapter tensor payload exceeds budget")
        if (not isinstance(offsets, list) or len(offsets) != 2
                or any(type(n) is not int or n < 0 for n in offsets)
                or offsets[1] - offsets[0] != size):
            raise AdapterError(f"Invalid tensor byte offsets: {name}")
        spans.append(tuple(offsets))
        if name.endswith(".delta"):
            weight = name.removesuffix(".delta")
            if (weight not in expected_shapes or not NORM.fullmatch(weight)
                    or len(expected_shapes[weight]) != 1
                    or shape != list(expected_shapes[weight])):
                raise AdapterError(f"Only native RMSNorm vectors may have dense deltas: {name}")
            norms.append(weight)
        else:
            suffix = next((s for s in (".lora_A", ".lora_B") if name.endswith(s)), None)
            weight = name.removesuffix(suffix) if suffix else ""
            if (not suffix or weight == HEAD or weight not in expected_shapes
                    or len(expected_shapes[weight]) != 2):
                raise AdapterError(f"Unknown adapter tensor: {name}")
            pairs.setdefault(weight, {})[suffix] = spec
    ranks = {}
    for weight, factors in pairs.items():
        if set(factors) != {".lora_A", ".lora_B"}:
            raise AdapterError(f"Adapter factors must be paired: {weight}")
        a, b = factors[".lora_A"], factors[".lora_B"]
        out_size, in_size = expected_shapes[weight]
        rank = a["shape"][0]
        if (len(a["shape"]) != 2 or len(b["shape"]) != 2
                or not 1 <= rank <= min(out_size, in_size)
                or a["shape"] != [rank, in_size] or b["shape"] != [out_size, rank]
                or a["dtype"] != b["dtype"]):
            raise AdapterError(f"Adapter factor shape, rank or dtype mismatch: {weight}")
        ranks[weight] = rank
    cursor = 0
    for begin, end in sorted(spans):
        if begin != cursor:
            raise AdapterError("Adapter data offsets overlap or contain gaps")
        cursor = end
    if file_bytes != 8 + header_bytes + cursor:
        raise AdapterError("Adapter payload size does not match file")
    return {"payload_bytes": payload, "file_bytes": file_bytes,
            "tensor_count": len(header), "ranks": ranks, "norm_deltas": sorted(norms)}


def merge_adapter(base_state: dict, path: Path) -> dict:
    import torch
    from safetensors import SafetensorError, safe_open

    shapes = {name: tuple(tensor.shape) for name, tensor in base_state.items()}
    details = validate_adapter(path, shapes)
    if HEAD in base_state and (EMBEDDING not in base_state or not torch.equal(base_state[HEAD], base_state[EMBEDDING])):
        raise AdapterError("Base must have its canonical tied embedding")
    expected_keys = {weight + suffix for weight in details["ranks"] for suffix in (".lora_A", ".lora_B")}
    expected_keys.update(weight + ".delta" for weight in details["norm_deltas"])
    try:
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            if set(handle.keys()) != expected_keys:
                raise AdapterError("Adapter keys changed while loading")
            tensors = {name: handle.get_tensor(name) for name in handle.keys()}
    except (SafetensorError, OSError) as exc:
        raise AdapterError("Invalid safetensors adapter") from exc
    if any(not bool(torch.isfinite(tensor).all()) for tensor in tensors.values()):
        raise AdapterError("Nonfinite adapter value")
    result = {}
    for name, tensor in base_state.items():
        if name == HEAD:
            continue
        value = tensor.detach().to(device="cpu", dtype=torch.float32).clone()
        if name in details["ranks"]:
            update = tensors[name + ".lora_B"].float() @ tensors[name + ".lora_A"].float()
            if not bool(torch.isfinite(update).all()):
                raise AdapterError(f"Nonfinite adapter product: {name}")
            value.add_(update)
        elif name in details["norm_deltas"]:
            value.add_(tensors[name + ".delta"].float())
        if not bool(torch.isfinite(value).all()):
            raise AdapterError(f"Nonfinite merged weight: {name}")
        value = value.to(dtype=torch.bfloat16)
        if not bool(torch.isfinite(value).all()):
            raise AdapterError(f"Merged weight overflows BF16: {name}")
        result[name] = value
    if HEAD in base_state:
        result[HEAD] = result[EMBEDDING]
    return result
