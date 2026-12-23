import json
import math
import os
import stat
import sys

import numpy as np
import torch
import torch.nn.functional as F

FORMAT = "depth-v1"
TYPES = ["rewrite_edit", "format_convert", "extraction", "list_transform",
         "chat", "code_write", "summarize", "story"]
AGREE_MIN = 0.97
KL_MAX = 0.05
MAX_CONFIG_BYTES = 64 * 1024
MAX_WEIGHTS_BYTES = 600 * 1024 * 1024
MAX_GATE_HIDDEN = 256
MAX_ADAPTER_RANK = 256
MAX_READOUT_RANK = 2048
MAX_LORA_RANK = 64
LORA_TARGETS = ("q", "k", "v", "o", "gate", "up", "down")
CONFIG_KEYS = {"format", "route_layers", "router_hidden", "adapter_rank", "exit_points", "probe_hidden",
               "readout_rank", "lora_rank", "lora_targets", "thresholds"}
FLOAT_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


class HandinError(Exception):
    pass


def _strict_json(data):
    def pairs(items):
        out = {}
        for k, v in items:
            if k in out:
                raise HandinError(f"depth_config.json repeats the key {k!r}")
            out[k] = v
        return out

    def bad_constant(name):
        raise HandinError(f"depth_config.json contains {name}, which is not JSON")

    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise HandinError("depth_config.json is not UTF-8")
    try:
        return json.loads(text, object_pairs_hook=pairs, parse_constant=bad_constant)
    except HandinError:
        raise
    except (ValueError, RecursionError) as e:
        raise HandinError(f"depth_config.json does not parse: {str(e)[:200]}")


def _int(v, name, lo, hi):
    if type(v) is not int or not lo <= v <= hi:
        raise HandinError(f"{name} must be an integer from {lo} to {hi}")
    return v


def _layers(v, name, lo, hi):
    if not isinstance(v, list) or any(type(x) is not int for x in v):
        raise HandinError(f"{name} must be a list of integers")
    if v != sorted(set(v)) or (v and not (lo <= v[0] and v[-1] <= hi)):
        raise HandinError(f"{name} must be sorted, without repeats, within {lo} to {hi}")
    return v


def parse_config(cfg, n_layers):
    if not isinstance(cfg, dict) or set(cfg) != CONFIG_KEYS:
        raise HandinError(f"depth_config.json must be an object with exactly the keys {sorted(CONFIG_KEYS)}")
    if cfg["format"] != FORMAT:
        raise HandinError(f"format must be {FORMAT!r}")
    out = {
        "route_layers": _layers(cfg["route_layers"], "route_layers", 0, n_layers - 1),
        "exit_points": _layers(cfg["exit_points"], "exit_points", 1, n_layers - 1),
        "router_hidden": _int(cfg["router_hidden"], "router_hidden", 0, MAX_GATE_HIDDEN),
        "probe_hidden": _int(cfg["probe_hidden"], "probe_hidden", 0, MAX_GATE_HIDDEN),
        "adapter_rank": _int(cfg["adapter_rank"], "adapter_rank", 0, MAX_ADAPTER_RANK),
        "readout_rank": _int(cfg["readout_rank"], "readout_rank", 0, MAX_READOUT_RANK),
        "lora_rank": _int(cfg["lora_rank"], "lora_rank", 0, MAX_LORA_RANK),
    }
    lt = cfg["lora_targets"]
    if not isinstance(lt, list) or any(t not in LORA_TARGETS for t in lt) or len(set(lt)) != len(lt):
        raise HandinError(f"lora_targets must be a list of distinct names from {list(LORA_TARGETS)}")
    if out["lora_rank"] == 0 and lt:
        raise HandinError("lora_targets must be empty when lora_rank is 0")
    out["lora_targets"] = [t for t in LORA_TARGETS if t in lt]
    th = cfg["thresholds"]
    if not isinstance(th, dict) or set(th) != {"router", "exit"}:
        raise HandinError("thresholds must be an object with the keys 'router' and 'exit'")
    for kind, layers in (("router", out["route_layers"]), ("exit", out["exit_points"])):
        d = th[kind]
        if not isinstance(d, dict) or set(d) != {str(l) for l in layers}:
            raise HandinError(f"thresholds.{kind} must have exactly one entry per layer in "
                              f"{'route_layers' if kind == 'router' else 'exit_points'}")
        for k, v in d.items():
            if type(v) not in (int, float) or not -sys.float_info.max <= v <= sys.float_info.max:
                raise HandinError(f"thresholds.{kind}[{k}] must be a finite number")
    out["thresholds"] = {k: {int(l): float(v) for l, v in th[k].items()} for k in ("router", "exit")}
    return out


def expected_shapes(c, dims):
    D = dims["D"]
    s = {}

    def gate(prefix, h):
        if h:
            s.update({f"{prefix}.w1": (h, D), f"{prefix}.b1": (h,), f"{prefix}.w2": (h,), f"{prefix}.b2": (1,)})
        else:
            s.update({f"{prefix}.w": (D,), f"{prefix}.b": (1,)})

    for l in c["route_layers"]:
        gate(f"router.{l}", c["router_hidden"])
        if c["adapter_rank"]:
            s[f"adapter.{l}.down"] = (c["adapter_rank"], D)
            s[f"adapter.{l}.up"] = (D, c["adapter_rank"])
    for e in c["exit_points"]:
        gate(f"probe.{e}", c["probe_hidden"])
        if c["readout_rank"]:
            s[f"readout.{e}.v"] = (c["readout_rank"], D)
            s[f"readout.{e}.u"] = (D, c["readout_rank"])
    r = c["lora_rank"]
    if r:
        for i in range(dims["L"]):
            for n in c["lora_targets"]:
                o, inp = dims["lin"][n]
                s[f"lora.{i}.{n}.A"] = (r, inp)
                s[f"lora.{i}.{n}.B"] = (o, r)
    return s


def _read_regular(path, limit):
    name = os.path.basename(path)
    try:
        before = os.lstat(path)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise HandinError(f"{name} is not a single-link regular file")
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as e:
        raise HandinError(f"{name} cannot be opened as a regular file ({e.strerror or e})") from None
    try:
        st = os.fstat(fd)
        if (not stat.S_ISREG(st.st_mode) or st.st_nlink != 1
                or (st.st_dev, st.st_ino) != (before.st_dev, before.st_ino)):
            raise HandinError(f"{name} changed while it was opened")
        if st.st_size > limit:
            raise HandinError(f"{name} is {st.st_size} bytes; the limit is {limit}")
        chunks, total = [], 0
        while True:
            b = os.read(fd, 1 << 24)
            if not b:
                break
            total += len(b)
            if total > limit:
                raise HandinError(f"{name} is larger than {limit} bytes")
            chunks.append(b)
        after = os.fstat(fd)
        current = os.lstat(path)
        fields = ("st_dev", "st_ino", "st_nlink", "st_size", "st_mtime_ns", "st_ctime_ns")
        if total != st.st_size or any(getattr(st, k) != getattr(other, k)
                                      for other in (before, after, current) for k in fields):
            raise HandinError(f"{name} changed while it was read")
        return b"".join(chunks)
    except OSError as e:
        raise HandinError(f"{name} cannot be read as a regular file ({e.strerror or e})") from None
    finally:
        os.close(fd)


def read_handin(folder, dims):
    try:
        st = os.lstat(folder)
    except (FileNotFoundError, NotADirectoryError):
        raise HandinError(f"{folder} does not exist") from None
    except OSError as e:
        raise HandinError(f"{folder} cannot be accessed ({e.strerror or e})") from None
    if not stat.S_ISDIR(st.st_mode):
        raise HandinError(f"{folder} is not a folder")
    try:
        names = sorted(os.listdir(folder))
    except OSError as e:
        raise HandinError(f"{folder} cannot be listed ({e.strerror or e})") from None
    if names != ["depth.safetensors", "depth_config.json"]:
        raise HandinError(f"{folder} must hold exactly depth.safetensors and depth_config.json; found {names[:10]}")
    config = _read_regular(os.path.join(folder, "depth_config.json"), MAX_CONFIG_BYTES)
    raw = _read_regular(os.path.join(folder, "depth.safetensors"), MAX_WEIGHTS_BYTES)
    return parse_handin(config, raw, dims)


def parse_handin(config, raw, dims):
    cfg = parse_config(_strict_json(config), dims["L"])
    from safetensors import deserialize, SafetensorError
    try:
        entries = deserialize(raw)
    except SafetensorError as e:
        raise HandinError(f"depth.safetensors does not load: {str(e)[:200]}")
    tensors = {}
    dtypes = {"F32": torch.float32, "BF16": torch.bfloat16, "F16": torch.float16}
    for name, entry in entries:
        if entry["dtype"] not in dtypes or not entry["data"]:
            raise HandinError(f"{name} has an unsupported dtype or is empty")
        tensors[name] = torch.frombuffer(entry["data"], dtype=dtypes[entry["dtype"]]).reshape(entry["shape"])
    want = expected_shapes(cfg, dims)
    if set(tensors) != set(want):
        missing = sorted(set(want) - set(tensors))[:5]
        extra = sorted(set(tensors) - set(want))[:5]
        raise HandinError(f"depth.safetensors tensor names do not match the configuration (missing {missing}, unexpected {extra})")
    for k, t in tensors.items():
        if tuple(t.shape) != want[k]:
            raise HandinError(f"{k} has shape {tuple(t.shape)}; expected {want[k]}")
        if t.dtype not in FLOAT_DTYPES:
            raise HandinError(f"{k} has dtype {t.dtype}; allowed are float32, bfloat16 and float16")
        if not torch.isfinite(t.float()).all():
            raise HandinError(f"{k} holds a value that is not finite")
    return cfg, tensors


def starter_config():
    return {"format": FORMAT, "route_layers": [], "router_hidden": 0, "adapter_rank": 0, "exit_points": [],
            "probe_hidden": 0, "readout_rank": 0, "lora_rank": 0, "lora_targets": [],
            "thresholds": {"router": {}, "exit": {}}}


def lin_module(layer, n):
    a, m = layer.self_attn, layer.mlp
    return {"q": a.q_proj, "k": a.k_proj, "v": a.v_proj, "o": a.o_proj,
            "gate": m.gate_proj, "up": m.up_proj, "down": m.down_proj}[n]


def load_model(path, device="cuda", dtype=torch.bfloat16):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(device).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def model_dims(model):
    lay = model.model.layers[0]
    return {"D": model.config.hidden_size, "L": model.config.num_hidden_layers,
            "lin": {n: tuple(lin_module(lay, n).weight.shape) for n in LORA_TARGETS}}


class DepthDecoder:

    def __init__(self, model, cfg, tensors, merge=True):
        from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
        self.rope = apply_rotary_pos_emb
        self.m = model
        self.c = cfg
        conf = model.config
        self.L = conf.num_hidden_layers
        self.D = conf.hidden_size
        self.hd = getattr(conf, "head_dim", None) or self.D // conf.num_attention_heads
        self.nq, self.nkv = conf.num_attention_heads, conf.num_key_value_heads
        lay = model.model.layers[0]
        self.W_L = sum(lin_module(lay, n).weight.numel() for n in LORA_TARGETS)
        self.W_kv = lay.self_attn.k_proj.weight.numel() + lay.self_attn.v_proj.weight.numel()
        self.full = self.L * self.W_L
        dev = model.model.embed_tokens.weight.device
        dt = model.model.embed_tokens.weight.dtype
        t = {k: v.to(dev) for k, v in tensors.items()}
        if merge and cfg["lora_rank"]:
            with torch.no_grad():
                for i, layer in enumerate(model.model.layers):
                    for n in cfg["lora_targets"]:
                        w = lin_module(layer, n).weight
                        w.copy_((w.float() + t[f"lora.{i}.{n}.B"].float() @ t[f"lora.{i}.{n}.A"].float()).to(w.dtype))
        f32 = lambda k: t[k].float()
        self.gates = {}
        for kind, layers, h in (("router", cfg["route_layers"], cfg["router_hidden"]),
                                ("probe", cfg["exit_points"], cfg["probe_hidden"])):
            for l in layers:
                p = f"{kind}.{l}"
                self.gates[(kind, l)] = ((f32(f"{p}.w1"), f32(f"{p}.b1"), f32(f"{p}.w2"), f32(f"{p}.b2")) if h
                                         else (f32(f"{p}.w"), f32(f"{p}.b")))
        self.adapters = {l: (t[f"adapter.{l}.down"].to(dt), t[f"adapter.{l}.up"].to(dt))
                         for l in cfg["route_layers"] if cfg["adapter_rank"]}
        self.readouts = {e: (t[f"readout.{e}.v"].to(dt), t[f"readout.{e}.u"].to(dt))
                         for e in cfg["exit_points"] if cfg["readout_rank"]}
        gc = lambda h: self.D * h + h if h else self.D
        self.cost = {"block": self.W_L, "kv": self.W_kv, "adapter": 2 * cfg["adapter_rank"] * self.D,
                     "router": gc(cfg["router_hidden"]), "probe": gc(cfg["probe_hidden"]),
                     "readout": 2 * cfg["readout_rank"] * self.D}
        self.route = set(cfg["route_layers"])
        self.exits = set(cfg["exit_points"])

    def gate(self, kind, l, x):
        g = self.gates[(kind, l)]
        if len(g) == 2:
            return x @ g[0] + g[1]
        return F.silu(x @ g[0].t() + g[1]) @ g[2] + g[3]

    def block(self, i, h, x, cos, sin):
        layer = self.m.model.layers[i]
        a = layer.self_attn
        B, T, _ = x.shape
        q = a.q_norm(a.q_proj(x).view(B, T, self.nq, self.hd)).transpose(1, 2)
        k = a.k_norm(a.k_proj(x).view(B, T, self.nkv, self.hd)).transpose(1, 2)
        v = a.v_proj(x).view(B, T, self.nkv, self.hd).transpose(1, 2)
        q, k = self.rope(q, k, cos, sin)
        rep = self.nq // self.nkv
        o = F.scaled_dot_product_attention(q, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1), is_causal=True)
        h2 = h + a.o_proj(o.transpose(1, 2).reshape(B, T, -1))
        y = layer.post_attention_layernorm(h2)
        m = layer.mlp
        return h2 + m.down_proj(F.silu(m.gate_proj(y)) * m.up_proj(y))

    @torch.no_grad()
    def forward(self, ids, scored):
        c = self.cost
        h = self.m.model.embed_tokens(ids)
        pos = torch.arange(ids.shape[1], device=ids.device)[None].expand(ids.shape[0], -1)
        cos, sin = self.m.model.rotary_emb(h, pos)
        cost = torch.zeros(scored.shape, dtype=torch.float64, device=ids.device)
        exited = torch.zeros_like(scored)
        out_h = torch.zeros_like(h)
        for i in range(self.L):
            layer = self.m.model.layers[i]
            x = layer.input_layernorm(h)
            blk = self.block(i, h, x, cos, sin)
            live = scored & ~exited
            if i in self.route:
                run = (self.gate("router", i, x.float()) > self.c["thresholds"]["router"][i]) | ~scored
                run = run & ~exited
                skip = live & ~run
                alt = h + (F.silu(x @ self.adapters[i][0].t()) @ self.adapters[i][1].t()) if i in self.adapters else h
                h_new = torch.where(run[..., None], blk, torch.where(skip[..., None], alt, h))
                cost += live * c["router"] + run * scored * c["block"] + skip * (c["kv"] + c["adapter"])
            else:
                run = ~exited
                h_new = torch.where(run[..., None], blk, h)
                cost += live * c["block"]
            cost += exited * scored * c["kv"]
            h = h_new
            e = i + 1
            if e in self.exits:
                live = scored & ~exited
                hf = h.float()
                pl = self.gate("probe", e, hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + 1e-6))
                ex = live & (pl > self.c["thresholds"]["exit"][e])
                cost += live * c["probe"]
                if ex.any():
                    ro = h + (h @ self.readouts[e][0].t()) @ self.readouts[e][1].t() if e in self.readouts else h
                    out_h = torch.where(ex[..., None], ro, out_h)
                    cost += ex * c["readout"]
                    exited = exited | ex
        final = torch.where(exited[..., None], out_h, h)
        return self.m.lm_head(self.m.model.norm(final[scored])), cost[scored]


def load_set(path):
    with np.load(path) as archive:
        z = {k: archive[k] for k in ("types", "prompt_len", "cont_len", "tokens")}
    if any(z[k].ndim != 1 or z[k].dtype.kind not in "iu" for k in ("types", "prompt_len", "cont_len", "tokens")):
        raise ValueError("token set must contain one-dimensional integer arrays")
    if not (len(z["types"]) == len(z["prompt_len"]) == len(z["cont_len"])) or not len(z["types"]):
        raise ValueError("incomplete token set")
    if (not np.all((0 <= z["types"]) & (z["types"] < len(TYPES))) or
            not np.all(z["prompt_len"] > 0) or not np.all(z["cont_len"] > 0) or
            sum(z["prompt_len"].tolist()) + sum(z["cont_len"].tolist()) != len(z["tokens"])):
        raise ValueError("invalid token set lengths or workload types")
    recs, off = [], 0
    for t, p, c in zip(z["types"].tolist(), z["prompt_len"].tolist(), z["cont_len"].tolist()):
        tok = z["tokens"][off:off + p + c].tolist()
        recs.append({"type": int(t), "prompt_ids": tok[:p], "cont_ids": tok[p:]})
        off += p + c
    return recs


def save_set(path, recs):
    toks = [np.asarray(r["prompt_ids"] + r["cont_ids"], dtype=np.int32) for r in recs]
    np.savez_compressed(path, types=np.asarray([r["type"] for r in recs], dtype=np.int8),
                        prompt_len=np.asarray([len(r["prompt_ids"]) for r in recs], dtype=np.int32),
                        cont_len=np.asarray([len(r["cont_ids"]) for r in recs], dtype=np.int32),
                        tokens=np.concatenate(toks))


def batches(recs, batch_size, device):
    order = sorted(range(len(recs)), key=lambda i: (len(recs[i]["prompt_ids"]) + len(recs[i]["cont_ids"]), i))
    for s in range(0, len(order), batch_size):
        rs = [recs[i] for i in order[s:s + batch_size]]
        T = max(len(r["prompt_ids"]) + len(r["cont_ids"]) - 1 for r in rs)
        ids = torch.zeros(len(rs), T, dtype=torch.long)
        scored = torch.zeros(len(rs), T, dtype=torch.bool)
        types = []
        for b, r in enumerate(rs):
            seq = r["prompt_ids"] + r["cont_ids"][:-1]
            ids[b, :len(seq)] = torch.tensor(seq)
            P = len(r["prompt_ids"])
            scored[b, P - 1:P - 1 + len(r["cont_ids"])] = True
            types += [r["type"]] * len(r["cont_ids"])
        yield ids.to(device), scored.to(device), torch.tensor(types, device=device)


@torch.no_grad()
def measure(decoder, teacher, recs, batch_size=16):
    dev = decoder.m.model.embed_tokens.weight.device
    n = torch.zeros(len(TYPES), dtype=torch.float64, device=dev)
    agree = torch.zeros_like(n)
    kl = torch.zeros_like(n)
    cost = torch.zeros_like(n)
    starter_cost = torch.zeros_like(n)
    nonfinite = 0
    for ids, scored, types in batches(recs, batch_size, dev):
        t_logits, t_cost = teacher.forward(ids, scored)
        starter_cost.index_add_(0, types, t_cost)
        if not torch.isfinite(t_logits).all():
            raise RuntimeError("the original model produced a non-finite logit; this is a fault of the machine or the runtime")
        s_logits, c = decoder.forward(ids, scored)
        bad = ~torch.isfinite(s_logits).all(-1)
        nonfinite += int(bad.sum())
        s_logits = torch.where(bad[:, None], torch.zeros_like(s_logits), s_logits)
        tl = F.log_softmax(t_logits.float(), -1)
        sl = F.log_softmax(s_logits.float(), -1)
        k = (tl.exp() * (tl - sl)).sum(-1).double()
        a = (t_logits.argmax(-1) == s_logits.argmax(-1)).double()
        n.index_add_(0, types, torch.ones_like(k))
        agree.index_add_(0, types, a)
        kl.index_add_(0, types, k)
        cost.index_add_(0, types, c)
        del t_logits, s_logits, tl, sl
    n, agree, kl, cost = (x.cpu().tolist() for x in (n, agree, kl, cost))
    starter_cost = starter_cost.cpu().tolist()
    expected = [0] * len(TYPES)
    for r in recs:
        expected[r["type"]] += len(r["cont_ids"])
    if n != expected or not sum(n) or not decoder.full > 0 or not math.isfinite(decoder.full) or any(
            not math.isfinite(c) or (c <= 0 if count else c != 0) for count, c in zip(n, cost)):
        raise RuntimeError("incomplete measurement or invalid charged cost")
    # The trusted decoder ran every layer at each scored position. Check the
    # full workload before a candidate fidelity failure can produce a verdict.
    if not math.isfinite(teacher.full) or teacher.full <= 0 or any(
            not math.isclose(c, count * teacher.full, rel_tol=1e-12) for count, c in zip(n, starter_cost)):
        raise RuntimeError("incomplete full-depth starter measurement")
    per = {TYPES[i]: {"positions": int(n[i]), "agreement": agree[i] / n[i], "mean_kl": kl[i] / n[i],
                      "cost_fraction": cost[i] / (n[i] * decoder.full)} for i in range(len(TYPES)) if n[i]}
    total_n, total_cost = sum(n), sum(cost)
    fails = [f"{nonfinite} scored positions gave a non-finite logit"] if nonfinite else []
    fails += [f"{t}: agreement {v['agreement']:.4f} < {AGREE_MIN}" for t, v in per.items() if not v["agreement"] >= AGREE_MIN]
    fails += [f"{t}: mean KL {v['mean_kl']:.4f} > {KL_MAX}" for t, v in per.items() if not v["mean_kl"] <= KL_MAX]
    return {"per_type": per, "positions": int(total_n), "cost_fraction": total_cost / (total_n * decoder.full),
            "starter_reduction_factor": (total_n * teacher.full) / sum(starter_cost),
            "reduction_factor": (total_n * decoder.full) / total_cost, "fidelity_failures": fails,
            "nonfinite_positions": nonfinite}
