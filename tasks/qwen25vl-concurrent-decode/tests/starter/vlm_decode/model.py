import torch
import torch.nn as nn

from .attention import naive_gqa_attention
from .layers import RMSNorm, SwiGLU, apply_rotary, rotary_cos_sin


class DecoderLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.q_proj = nn.Linear(cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim, bias=True)
        self.k_proj = nn.Linear(cfg.hidden_size, cfg.num_key_value_heads * cfg.head_dim, bias=True)
        self.v_proj = nn.Linear(cfg.hidden_size, cfg.num_key_value_heads * cfg.head_dim, bias=True)
        self.o_proj = nn.Linear(cfg.num_attention_heads * cfg.head_dim, cfg.hidden_size, bias=False)
        self.mlp = SwiGLU(cfg.hidden_size, cfg.intermediate_size)

    def step(self, hidden, cache, layer_idx, cos, sin):
        cfg = self.cfg
        batch = hidden.shape[0]
        residual = hidden
        hidden = self.input_layernorm(hidden)

        q = self.q_proj(hidden).view(batch, 1, cfg.num_attention_heads, cfg.head_dim).transpose(1, 2)
        k = self.k_proj(hidden).view(batch, 1, cfg.num_key_value_heads, cfg.head_dim).transpose(1, 2)
        v = self.v_proj(hidden).view(batch, 1, cfg.num_key_value_heads, cfg.head_dim).transpose(1, 2)
        q, k = apply_rotary(q, k, cos, sin)

        cache.append(layer_idx, k, v)

        scaling = cfg.head_dim ** -0.5
        attn_out = naive_gqa_attention(q, cache.keys[layer_idx], cache.values[layer_idx],
                                        cache.mask, cfg.num_attention_heads, cfg.num_key_value_heads, scaling)
        attn_out = attn_out.transpose(1, 2).reshape(batch, 1, cfg.num_attention_heads * cfg.head_dim)
        hidden = residual + self.o_proj(attn_out)

        residual = hidden
        hidden = residual + self.mlp(self.post_attention_layernorm(hidden))
        return hidden


class DecoderModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(DecoderLayer(cfg) for _ in range(cfg.num_hidden_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    @torch.inference_mode()
    def decode_step(self, token_ids, cache):
        cfg = self.cfg
        hidden = self.embed_tokens(token_ids).unsqueeze(1)
        cos, sin = rotary_cos_sin(cfg.head_dim, cfg.rope_theta, cache.rope_offset,
                                   hidden.dtype, hidden.device)
        cache.extend_mask()
        for layer_idx, layer in enumerate(self.layers):
            hidden = layer.step(hidden, cache, layer_idx, cos, sin)
        hidden = self.norm(hidden)
        logits = self.lm_head(hidden[:, -1, :])
        cache.advance_rope()
        return logits.argmax(dim=-1)
