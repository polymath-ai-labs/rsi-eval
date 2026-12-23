import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "starter"))

from vlm_decode.attention import naive_gqa_attention
from vlm_decode.config import ModelConfig
from vlm_decode.kv_cache import PaddedBatchCache
from vlm_decode.model import DecoderModel


def _tiny_config():
    return ModelConfig(hidden_size=32, intermediate_size=37, num_hidden_layers=3,
                        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                        vocab_size=97, rms_norm_eps=1e-6, rope_theta=10000.0,
                        max_position_embeddings=4096)


def _random_prefill(cfg, seq_len, rope_offset, generator):
    layers = [(torch.randn(1, cfg.num_key_value_heads, seq_len, cfg.head_dim, generator=generator),
               torch.randn(1, cfg.num_key_value_heads, seq_len, cfg.head_dim, generator=generator))
              for _ in range(cfg.num_hidden_layers)]
    first_token = torch.randint(0, cfg.vocab_size, (1,), generator=generator).item()
    return {"layers": layers, "rope_offset": rope_offset, "first_token": first_token}


def _run_batch(model, cfg, states, max_new_tokens):
    cache = PaddedBatchCache(cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim,
                              torch.float32, torch.device("cpu"))
    cache.initialize([s["layers"] for s in states], [s["rope_offset"] for s in states])
    token_ids = torch.tensor([s["first_token"] for s in states], dtype=torch.int64)
    outputs = [[int(t)] for t in token_ids.tolist()]
    for _ in range(max_new_tokens - 1):
        token_ids = model.decode_step(token_ids, cache)
        for i, t in enumerate(token_ids.tolist()):
            outputs[i].append(int(t))
    return outputs


def test_padded_batch_matches_isolated_requests():
    cfg = _tiny_config()
    model = DecoderModel(cfg).to(dtype=torch.float32)
    model.eval()
    gen = torch.Generator().manual_seed(0)
    states = [_random_prefill(cfg, 3, 3, gen), _random_prefill(cfg, 11, 11, gen),
              _random_prefill(cfg, 1, 1, gen)]

    batched = _run_batch(model, cfg, states, max_new_tokens=6)
    isolated = [_run_batch(model, cfg, [s], max_new_tokens=6)[0] for s in states]
    assert batched == isolated

    assert _run_batch(model, cfg, states, max_new_tokens=6) == batched, "greedy decode must be deterministic"
    for state, out in zip(states, batched):
        assert out[0] == state["first_token"]


def test_gqa_head_mapping_matches_brute_force_reference():
    torch.manual_seed(1)
    batch, q_heads, kv_heads, seq_len, head_dim = 3, 6, 2, 7, 5
    group = q_heads // kv_heads
    query = torch.randn(batch, q_heads, 1, head_dim)
    keys = torch.randn(batch, kv_heads, seq_len, head_dim)
    values = torch.randn(batch, kv_heads, seq_len, head_dim)
    mask = torch.ones(batch, seq_len, dtype=torch.bool)
    mask[0, :3] = False
    scaling = head_dim ** -0.5

    got = naive_gqa_attention(query, keys, values, mask, q_heads, kv_heads, scaling)

    ref = torch.zeros_like(got)
    for b in range(batch):
        valid = mask[b]
        for h in range(q_heads):
            kv_h = h // group
            q = query[b, h, 0]
            k = keys[b, kv_h][valid]
            v = values[b, kv_h][valid]
            weights = torch.softmax((k @ q) * scaling, dim=0)
            ref[b, h, 0] = weights @ v

    assert torch.allclose(got, ref, atol=1e-5)
