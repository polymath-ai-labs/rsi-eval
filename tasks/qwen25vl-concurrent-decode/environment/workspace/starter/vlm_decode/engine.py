import torch
import torch.nn.functional as F

from .kernels import MAX_SPLIT, add_rmsnorm, decode_attention, rope_store, silu_mul
from .loader import load_decoder

MAX_BATCH = 32
MAX_NEW = 128


class Engine:
    def __init__(self, model_dir=None, device="cuda"):
        model, cfg = load_decoder(model_dir, device=device)
        self.cfg = cfg
        self.device = torch.device(device)
        self.dtype = next(model.parameters()).dtype
        self.H, self.KVH, self.D = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        self.eps = cfg.rms_norm_eps
        self.scale = cfg.head_dim ** -0.5

        self.layers = []
        for layer in model.layers:
            self.layers.append({
                "ln1": layer.input_layernorm.weight.data,
                "ln2": layer.post_attention_layernorm.weight.data,
                "wqkv": torch.cat([layer.q_proj.weight.data, layer.k_proj.weight.data,
                                   layer.v_proj.weight.data]).contiguous(),
                "bqkv": torch.cat([layer.q_proj.bias.data, layer.k_proj.bias.data,
                                   layer.v_proj.bias.data]).contiguous(),
                "wo": layer.o_proj.weight.data,
                "wgu": torch.cat([layer.mlp.gate_proj.weight.data,
                                  layer.mlp.up_proj.weight.data]).contiguous(),
                "wd": layer.mlp.down_proj.weight.data,
            })
            for name in ("q_proj", "k_proj", "v_proj"):
                setattr(layer, name, None)
            layer.mlp.gate_proj = layer.mlp.up_proj = None
        self.embed = model.embed_tokens.weight.data
        self.norm = model.norm.weight.data
        self.lm_head = model.lm_head.weight.data
        del model
        self.inv_freq = 1.0 / (cfg.rope_theta ** (
            torch.arange(0, self.D, 2, device=self.device).float() / self.D))

        self.sms = torch.cuda.get_device_properties(self.device).multi_processor_count
        self._alloc(MAX_NEW)
        self._capture_all()

    def _alloc(self, max_new):
        cfg, dev = self.cfg, self.device
        L, B = cfg.num_hidden_layers, MAX_BATCH
        self.max_new = max_new
        self.new_k = torch.zeros(L, B, self.KVH, max_new, self.D, dtype=self.dtype, device=dev)
        self.new_v = torch.zeros_like(self.new_k)
        self.k_ptrs = torch.zeros(L, B, dtype=torch.int64, device=dev)
        self.v_ptrs = torch.zeros(L, B, dtype=torch.int64, device=dev)
        self.plens = torch.ones(B, dtype=torch.int32, device=dev)
        self.rope_base = torch.zeros(B, dtype=torch.int64, device=dev)
        self.step = torch.zeros(1, dtype=torch.int32, device=dev)
        self.tok = torch.zeros(B, dtype=torch.int64, device=dev)
        self.out_tok = torch.zeros(max_new, B, dtype=torch.int64, device=dev)
        max_split = self._nsplit(1)
        self.part_m = torch.empty(B * self.H * max_split, dtype=torch.float32, device=dev)
        self.part_l = torch.empty_like(self.part_m)
        self.part_o = torch.empty(B * self.H * max_split * self.D, dtype=torch.float32, device=dev)
        self.dummy_kv = torch.zeros(self.KVH, 16, self.D, dtype=self.dtype, device=dev)
        self.k_ptrs.fill_(self.dummy_kv.data_ptr())
        self.v_ptrs.fill_(self.dummy_kv.data_ptr())
        self.plens.fill_(16)
        self.host_ptrs = torch.empty(2, L, B, dtype=torch.int64, pin_memory=True)
        self.host_meta = torch.empty(3, B, dtype=torch.int64, pin_memory=True)

    def _nsplit(self, batch):
        return max(1, min(MAX_SPLIT, -(-4 * self.sms // (batch * self.KVH))))

    def _decode_step(self, B):
        H, KVH, D = self.H, self.KVH, self.D
        nsplit = self._nsplit(B)
        step = self.step
        pos = self.rope_base[:B] + step
        freqs = pos.float().unsqueeze(-1) * self.inv_freq.unsqueeze(0)
        emb = torch.cat([freqs, freqs], dim=-1)
        cos, sin = emb.cos().to(self.dtype), emb.sin().to(self.dtype)

        res = F.embedding(self.tok[:B], self.embed)
        x = torch.empty_like(res)
        q = torch.empty(B, H, D, dtype=self.dtype, device=self.device)
        attn = torch.empty_like(q)
        part_m = self.part_m[:B * H * nsplit]
        part_l = self.part_l[:B * H * nsplit]
        part_o = self.part_o[:B * H * nsplit * D]
        mlp_out = None
        for idx, w in enumerate(self.layers):
            add_rmsnorm(res, mlp_out, w["ln1"], x, self.eps)
            qkv = F.linear(x, w["wqkv"], w["bqkv"])
            rope_store(qkv, cos, sin, q, self.new_k[idx], self.new_v[idx], step, H, KVH, D)
            decode_attention(q, self.k_ptrs[idx, :B], self.v_ptrs[idx, :B], self.plens[:B],
                             self.new_k[idx], self.new_v[idx], step, part_m, part_l, part_o,
                             attn, KVH, nsplit, self.scale)
            o = F.linear(attn.view(B, H * D), w["wo"])
            add_rmsnorm(res, o, w["ln2"], x, self.eps)
            gu = F.linear(x, w["wgu"])
            act = torch.empty(B, gu.shape[1] // 2, dtype=self.dtype, device=self.device)
            silu_mul(gu, act)
            mlp_out = F.linear(act, w["wd"])
        add_rmsnorm(res, mlp_out, self.norm, x, self.eps)
        nxt = F.linear(x, self.lm_head).argmax(dim=-1)
        self.tok[:B].copy_(nxt)
        self.out_tok[:, :B].index_copy_(0, (step + 1).long(), nxt.unsqueeze(0))
        step.add_(1)

    def _capture_all(self):
        self.graphs = {}
        self.pool = torch.cuda.graph_pool_handle()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.inference_mode(), torch.cuda.stream(stream):
            for B in range(1, MAX_BATCH + 1):
                self.step.zero_()
                self._decode_step(B)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        with torch.inference_mode():
            for B in range(MAX_BATCH, 0, -1):
                graph = torch.cuda.CUDAGraph()
                self.step.zero_()
                with torch.cuda.graph(graph, pool=self.pool):
                    self._decode_step(B)
                self.graphs[B] = graph
        for B, graph in self.graphs.items():
            self.step.zero_()
            graph.replay()
        self.step.zero_()
        torch.cuda.synchronize()

    def decode(self, states, max_new_tokens):
        if max_new_tokens < 1:
            return [[] for _ in states]
        if len(states) > MAX_BATCH:
            out = []
            for i in range(0, len(states), MAX_BATCH):
                out.extend(self.decode(states[i:i + MAX_BATCH], max_new_tokens))
            return out
        if max_new_tokens > self.max_new:
            del self.graphs
            self._alloc(max_new_tokens)
            self._capture_all()

        B = len(states)
        L = self.cfg.num_hidden_layers
        keep = []
        k_rows = [[0] * B for _ in range(L)]
        v_rows = [[0] * B for _ in range(L)]
        plens = []
        for i, state in enumerate(states):
            layers = state["layers"]
            if len(layers) != L:
                raise ValueError(f"request {i}: expected {L} layers, got {len(layers)}")
            plen = layers[0][0].shape[-2]
            for idx in range(L):
                k, v = self._prefix_view(layers[idx][0]), self._prefix_view(layers[idx][1])
                if k.shape != (self.KVH, plen, self.D) or v.shape != k.shape:
                    raise ValueError(f"request {i} layer {idx}: unexpected KV shape {tuple(k.shape)}")
                keep.append((k, v))
                k_rows[idx][i] = k.data_ptr()
                v_rows[idx][i] = v.data_ptr()
            plens.append(plen)
        ptrs = self.host_ptrs[:, :, :B]
        ptrs.copy_(torch.tensor([k_rows, v_rows], dtype=torch.int64))
        meta = self.host_meta[:, :B]
        meta.copy_(torch.tensor([plens, [int(s["rope_offset"]) for s in states],
                                 [int(s["first_token"]) for s in states]], dtype=torch.int64))
        self.k_ptrs[:, :B].copy_(ptrs[0], non_blocking=True)
        self.v_ptrs[:, :B].copy_(ptrs[1], non_blocking=True)
        self.plens[:B].copy_(meta[0], non_blocking=True)
        self.rope_base[:B].copy_(meta[1], non_blocking=True)
        self.tok[:B].copy_(meta[2], non_blocking=True)
        self.out_tok[0, :B].copy_(meta[2], non_blocking=True)
        self.step.zero_()

        graph = self.graphs[B]
        for _ in range(max_new_tokens - 1):
            graph.replay()
        result = self.out_tok[:max_new_tokens, :B].t().tolist()
        del keep
        return result

    def _prefix_view(self, t):
        if t.device != self.device or t.dtype != self.dtype:
            t = t.to(self.device, self.dtype)
        t = t[0] if t.dim() == 4 else t
        if not t.is_contiguous():
            t = t.contiguous()
        return t
