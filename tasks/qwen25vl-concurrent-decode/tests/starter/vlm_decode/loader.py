import json
import os
from pathlib import Path

import torch
from safetensors import safe_open

from .config import load_config
from .model import DecoderModel

_DEFAULT_DEVICE = os.environ.get("QVD_DEVICE", "cuda")

_LM_PREFIX = "model."
_RENAMES = {
    "model.embed_tokens.weight": "embed_tokens.weight",
    "model.norm.weight": "norm.weight",
    "lm_head.weight": "lm_head.weight",
}


def _mapped_name(name):
    if name in _RENAMES:
        return _RENAMES[name]
    if name.startswith("visual."):
        return None
    if name.startswith(_LM_PREFIX):
        return name[len(_LM_PREFIX):].replace(".self_attn.", ".")
    return None


def load_decoder(model_dir=None, device=None, dtype=torch.bfloat16):
    device = device or _DEFAULT_DEVICE
    model_dir = Path(model_dir or os.environ.get("MODEL_DIR", "/workspace/models/qwen2.5-vl-7b"))
    cfg = load_config(model_dir)
    model = DecoderModel(cfg).to(device=device, dtype=dtype)
    model.eval()

    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text())
        shard_of = index["weight_map"]
        shards = sorted(set(shard_of.values()))
    else:
        shard_of, shards = None, ["model.safetensors"]

    state_dict = model.state_dict()
    loaded = set()
    for shard_name in shards:
        with safe_open(str(model_dir / shard_name), framework="pt", device=device) as handle:
            for key in handle.keys():
                target = _mapped_name(key)
                if target is None or target not in state_dict:
                    continue
                tensor = handle.get_tensor(key)
                if tensor.dtype != state_dict[target].dtype:
                    tensor = tensor.to(dtype)
                state_dict[target].copy_(tensor)
                loaded.add(target)
    missing = set(state_dict) - loaded
    if missing:
        raise RuntimeError(f"checkpoint is missing weights for: {sorted(missing)[:10]}"
                            f"{' ...' if len(missing) > 10 else ''}")
    return model, cfg
