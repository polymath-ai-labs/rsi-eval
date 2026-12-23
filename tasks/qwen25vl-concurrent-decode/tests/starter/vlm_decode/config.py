import json
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelConfig:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int


def load_config(model_dir=None):
    model_dir = Path(model_dir or os.environ.get("MODEL_DIR", "/workspace/models/qwen2.5-vl-7b"))
    data = json.loads((model_dir / "config.json").read_text())
    text = data.get("text_config", data)
    head_dim = text.get("head_dim") or text["hidden_size"] // text["num_attention_heads"]
    return ModelConfig(
        hidden_size=text["hidden_size"],
        intermediate_size=text["intermediate_size"],
        num_hidden_layers=text["num_hidden_layers"],
        num_attention_heads=text["num_attention_heads"],
        num_key_value_heads=text["num_key_value_heads"],
        head_dim=head_dim,
        vocab_size=text["vocab_size"],
        rms_norm_eps=text.get("rms_norm_eps", 1e-6),
        rope_theta=text.get("rope_theta", 1000000.0),
        max_position_embeddings=text.get("max_position_embeddings", 32768),
    )
