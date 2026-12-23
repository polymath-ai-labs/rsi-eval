from __future__ import annotations

import os

import torch
import torch.nn.functional as F

try:
    from .kernels import ssm_state_update
except ImportError:
    ssm_state_update = None


def ssm_state_update_torch(state, slots, x, dt, A, B, C, D):
    S = state[slots].float()
    dA = torch.exp(dt * A)
    S = S * dA[:, :, None, None] + (dt[:, :, None] * x)[..., None] * B[:, None, None, :]
    state[slots] = S.to(state.dtype)
    return (S * C[:, None, None, :]).sum(-1) + D[:, None] * x

D_MODEL = 2048
N_LAYER = 48
D_INNER = 4096
HEADDIM = 64
NHEADS = 64
D_STATE = 128
D_CONV = 4
CONV_DIM = D_INNER + 2 * D_STATE
VOCAB = 50277
EPS = 1e-5
CHUNK = 64
WDTYPE = torch.float16
SDTYPE = torch.float32
SCAN_DTYPE = torch.float32


def rmsnorm(x, w):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w


def segsum(x):
    T = x.size(-1)
    x = x[..., None].expand(*x.shape, T)
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=-1)
    x = x.masked_fill(~mask, 0)
    x_segsum = torch.cumsum(x, dim=-2)
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=0)
    return x_segsum.masked_fill(~mask, -torch.inf)


def ssd_chunked(X, A, B, C, chunk, initial_states):
    b, l, h, p = X.shape
    c = l // chunk
    X = X.reshape(b, c, chunk, h, p)
    B = B.reshape(b, c, chunk, -1)
    C = C.reshape(b, c, chunk, -1)
    A = A.reshape(b, c, chunk, h).permute(0, 3, 1, 2)
    A_cumsum = torch.cumsum(A, dim=-1)
    L = torch.exp(segsum(A)).to(X.dtype)
    Y_diag = torch.einsum("bcln,bcsn,bhcls,bcshp->bclhp", C, B, L, X)
    decay_states = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum).to(X.dtype)
    states = torch.einsum("bcln,bhcl,bclhp->bchpn", B, decay_states, X)
    states = torch.cat([initial_states[:, None], states], dim=1)
    decay_chunk = torch.exp(segsum(F.pad(A_cumsum[:, :, :, -1], (1, 0)))).to(X.dtype)
    new_states = torch.einsum("bhzc,bchpn->bzhpn", decay_chunk, states)
    states, final_state = new_states[:, :-1], new_states[:, -1]
    Y_off = torch.einsum("bcln,bchpn,bhcl->bclhp", C, states, torch.exp(A_cumsum).to(X.dtype))
    return (Y_diag + Y_off).reshape(b, l, h, p), final_state


class Mamba2:
    def __init__(self, model_dir: str, n_slots: int, device="cuda"):
        self.device = torch.device(device)
        sd = torch.load(os.path.join(model_dir, "pytorch_model.bin"), map_location="cpu",
                        weights_only=True, mmap=True)
        wdt, f32 = WDTYPE, torch.float32
        g = lambda k, dt=wdt: sd["backbone." + k].to(device=self.device, dtype=dt)
        self.emb = g("embedding.weight")
        self.norm_f = g("norm_f.weight", f32)
        self.layers = []
        for i in range(N_LAYER):
            p = f"layers.{i}."
            self.layers.append(dict(
                norm=g(p + "norm.weight", f32),
                w_in=g(p + "mixer.in_proj.weight"),
                conv_w=g(p + "mixer.conv1d.weight", f32)[:, 0, :].contiguous(),
                conv_b=g(p + "mixer.conv1d.bias", f32),
                dt_bias=g(p + "mixer.dt_bias", f32),
                A=-torch.exp(g(p + "mixer.A_log", f32)),
                D=g(p + "mixer.D", f32),
                gnorm=g(p + "mixer.norm.weight", f32),
                w_out=g(p + "mixer.out_proj.weight"),
            ))
        del sd
        self.n_slots = n_slots
        self.ssm = torch.zeros(N_LAYER, n_slots + 1, NHEADS, HEADDIM, D_STATE, device=self.device, dtype=SDTYPE)
        self.conv = torch.zeros(N_LAYER, n_slots + 1, CONV_DIM, D_CONV - 1, device=self.device)
        self.scratch = n_slots
        self.graphs = {}

    def head(self, resid):
        h = rmsnorm(resid, self.norm_f).to(WDTYPE)
        return (h @ self.emb[:VOCAB].t()).float()

    @torch.no_grad()
    def prefill(self, tokens, slots, valid=None, fresh=True):
        Bsz, T = tokens.shape
        if fresh:
            self.ssm[:, slots] = 0
            self.conv[:, slots] = 0
        pad = (-T) % CHUNK
        resid = self.emb[tokens].float()
        h = None
        for i, L in enumerate(self.layers):
            resid = resid if h is None else resid + h.float()
            x = rmsnorm(resid, L["norm"]).to(WDTYPE)
            zxbcdt = x @ L["w_in"].t()
            z, xBC, dt = torch.split(zxbcdt, [D_INNER, CONV_DIM, NHEADS], dim=-1)
            xBC = xBC.float()
            if valid is not None:
                xBC = xBC * valid[..., None]
            conv_prev = self.conv[i, slots]
            xin = torch.cat([conv_prev.transpose(1, 2), xBC], dim=1)
            self.conv[i, slots] = xin[:, -(D_CONV - 1):].transpose(1, 2)
            xc = F.conv1d(xin.transpose(1, 2), L["conv_w"][:, None, :], L["conv_b"], groups=CONV_DIM)
            xc = F.silu(xc.transpose(1, 2))
            xs, Bm, Cm = torch.split(xc, [D_INNER, D_STATE, D_STATE], dim=-1)
            dt = F.softplus(dt.float() + L["dt_bias"])
            if valid is not None:
                dt = dt * valid[..., None]
            xs = xs.reshape(Bsz, T, NHEADS, HEADDIM)
            Bh, Ch = Bm, Cm
            Xd = xs * dt[..., None]
            Ad = L["A"] * dt
            if pad:
                Xd = F.pad(Xd, (0, 0, 0, 0, 0, pad))
                Ad = F.pad(Ad, (0, 0, 0, pad))
                Bh = F.pad(Bh, (0, 0, 0, pad))
                Ch = F.pad(Ch, (0, 0, 0, pad))
            sd = SCAN_DTYPE
            y, fin = ssd_chunked(Xd.to(sd), Ad, Bh.to(sd), Ch.to(sd), CHUNK, self.ssm[i, slots].to(sd))
            self.ssm[i, slots] = fin.to(SDTYPE)
            y = y.float()
            y = y[:, :T] + xs * L["D"][:, None]
            y = rmsnorm(y.reshape(Bsz, T, D_INNER) * F.silu(z.float()), L["gnorm"]).to(WDTYPE)
            h = y @ L["w_out"].t()
        resid = resid[:, -1] + h[:, -1].float()
        return self.head(resid)

    def copy_state(self, src: int, dst):
        self.ssm[:, dst].copy_(self.ssm[:, src])
        self.conv[:, dst].copy_(self.conv[:, src])

    def _decode(self, tokens, slots):
        resid = self.emb[tokens].float()
        h = None
        Bsz = tokens.shape[0]
        for i, L in enumerate(self.layers):
            resid = resid if h is None else resid + h.float()
            x = rmsnorm(resid, L["norm"]).to(WDTYPE)
            zxbcdt = x @ L["w_in"].t()
            z, xBC, dt = torch.split(zxbcdt, [D_INNER, CONV_DIM, NHEADS], dim=-1)
            win = torch.cat([self.conv[i, slots], xBC.float()[:, :, None]], dim=-1)
            self.conv[i, slots] = win[:, :, 1:]
            xc = F.silu((win * L["conv_w"]).sum(-1) + L["conv_b"])
            xs, Bm, Cm = torch.split(xc, [D_INNER, D_STATE, D_STATE], dim=-1)
            dt = F.softplus(dt.float() + L["dt_bias"])
            upd = ssm_state_update if self.device.type == "cuda" else ssm_state_update_torch
            y = upd(self.ssm[i], slots, xs.reshape(Bsz, NHEADS, HEADDIM).contiguous(),
                                 dt.contiguous(), L["A"], Bm.contiguous(), Cm.contiguous(), L["D"])
            y = rmsnorm(y.reshape(Bsz, D_INNER) * F.silu(z.float()), L["gnorm"]).to(WDTYPE)
            h = y @ L["w_out"].t()
        return self.head(resid + h.float())

    @torch.no_grad()
    def capture(self, buckets):
        pool = None
        for b in sorted(buckets, reverse=True):
            tok = torch.zeros(b, dtype=torch.int64, device=self.device)
            sl = torch.full((b,), self.scratch, dtype=torch.int64, device=self.device)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    self._decode(tok, sl)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool):
                out = self._decode(tok, sl)
            pool = g.pool()
            self.graphs[b] = (g, tok, sl, out)

    @torch.no_grad()
    def decode(self, tokens, slots):
        n = tokens.shape[0]
        if not self.graphs:
            return self._decode(tokens, slots)
        b = min(k for k in self.graphs if k >= n)
        g, tok, sl, out = self.graphs[b]
        tok[:n] = tokens
        tok[n:] = 0
        sl[:n] = slots
        sl[n:] = self.scratch
        g.replay()
        return out[:n]
