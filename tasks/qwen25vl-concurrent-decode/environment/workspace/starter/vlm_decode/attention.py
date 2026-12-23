import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def naive_gqa_attention(query, keys, values, mask, num_attention_heads, num_kv_heads, scaling):
    group = num_attention_heads // num_kv_heads
    keys_rep = keys.repeat_interleave(group, dim=1)
    values_rep = values.repeat_interleave(group, dim=1)
    attn_mask = mask[:, None, None, :]
    with sdpa_kernel(backends=[SDPBackend.MATH]):
        out = F.scaled_dot_product_attention(query, keys_rep, values_rep, attn_mask=attn_mask,
                                              scale=scaling)
    return out
