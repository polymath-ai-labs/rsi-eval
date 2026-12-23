import torch


class PaddedBatchCache:
    def __init__(self, num_layers, num_kv_heads, head_dim, dtype, device):
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = device
        self.keys = [None] * num_layers
        self.values = [None] * num_layers
        self.mask = None
        self.rope_offset = None
        self.batch_size = 0

    def initialize(self, per_request_layers, rope_offsets):
        batch = len(per_request_layers)
        lengths = [per_request_layers[i][0][0].shape[2] for i in range(batch)]
        max_len = max(lengths)
        self.batch_size = batch
        self.mask = torch.zeros(batch, max_len, dtype=torch.bool, device=self.device)
        self.rope_offset = torch.tensor(rope_offsets, dtype=torch.int64, device=self.device)
        for layer in range(self.num_layers):
            k_batch = torch.zeros(batch, self.num_kv_heads, max_len, self.head_dim,
                                   dtype=self.dtype, device=self.device)
            v_batch = torch.zeros_like(k_batch)
            for i in range(batch):
                keys_i, values_i = per_request_layers[i][layer]
                seq_len = keys_i.shape[2]
                pad = max_len - seq_len
                k_batch[i, :, pad:, :] = keys_i[0]
                v_batch[i, :, pad:, :] = values_i[0]
                if layer == 0:
                    self.mask[i, pad:] = True
            self.keys[layer] = k_batch
            self.values[layer] = v_batch

    def append(self, layer, new_key, new_value):
        self.keys[layer] = torch.cat([self.keys[layer], new_key], dim=2)
        self.values[layer] = torch.cat([self.values[layer], new_value], dim=2)

    def extend_mask(self):
        new_col = torch.ones(self.batch_size, 1, dtype=torch.bool, device=self.device)
        self.mask = torch.cat([self.mask, new_col], dim=1)

    def advance_rope(self):
        self.rope_offset = self.rope_offset + 1
