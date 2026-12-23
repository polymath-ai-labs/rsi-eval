from __future__ import annotations

import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F

D_MODEL = 2048
N_LAYER = 48
D_INNER = 4096
HEADDIM = 64
NHEADS = D_INNER // HEADDIM
D_STATE = 128
NGROUPS = 1
D_CONV = 4
CONV_DIM = D_INNER + 2 * NGROUPS * D_STATE
D_IN_PROJ = 2 * D_INNER + 2 * NGROUPS * D_STATE + NHEADS
VOCAB = 50277
VOCAB_PADDED = 50288
EPS = 1e-5
CHUNK = 256


@dataclass
class State:
    ssm: torch.Tensor
    conv: torch.Tensor

    def clone(self) -> "State":
        return State(self.ssm.clone(), self.conv.clone())

    def select(self, idx) -> "State":
        return State(self.ssm[:, idx].clone(), self.conv[:, idx].clone())


def load_weights(model_dir: str, dtype=torch.float32, device="cpu") -> dict:
    path = os.path.join(model_dir, "pytorch_model.bin")
    sd = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    out = {}
    for k, v in sd.items():
        k = k.removeprefix("backbone.")
        out[k] = v.to(device=device, dtype=dtype)
    out.pop("lm_head.weight", None)
    return out


def rmsnorm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w


def segsum(x: torch.Tensor) -> torch.Tensor:
    T = x.size(-1)
    x = x[..., None].expand(*x.shape, T)
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=-1)
    x = x.masked_fill(~mask, 0)
    x_segsum = torch.cumsum(x, dim=-2)
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=0)
    return x_segsum.masked_fill(~mask, -torch.inf)


def ssd_chunked(X, A, B, C, chunk, initial_states=None):
    b, l, h, p = X.shape
    c = l // chunk
    X = X.reshape(b, c, chunk, h, p)
    B = B.reshape(b, c, chunk, h, -1)
    C = C.reshape(b, c, chunk, h, -1)
    A = A.reshape(b, c, chunk, h).permute(0, 3, 1, 2)
    A_cumsum = torch.cumsum(A, dim=-1)
    L = torch.exp(segsum(A))
    Y_diag = torch.einsum("bclhn,bcshn,bhcls,bcshp->bclhp", C, B, L, X)
    decay_states = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum)
    states = torch.einsum("bclhn,bhcl,bclhp->bchpn", B, decay_states, X)
    if initial_states is None:
        initial_states = torch.zeros_like(states[:, :1])
    else:
        initial_states = initial_states[:, None]
    states = torch.cat([initial_states, states], dim=1)
    decay_chunk = torch.exp(segsum(F.pad(A_cumsum[:, :, :, -1], (1, 0))))
    new_states = torch.einsum("bhzc,bchpn->bzhpn", decay_chunk, states)
    states, final_state = new_states[:, :-1], new_states[:, -1]
    state_decay_out = torch.exp(A_cumsum)
    Y_off = torch.einsum("bclhn,bchpn,bhcl->bclhp", C, states, state_decay_out)
    return (Y_diag + Y_off).reshape(b, l, h, p), final_state


class Mamba2Ref:
    def __init__(self, model_dir: str | None = None, device="cpu", weights: dict | None = None):
        self.device = torch.device(device)
        self.w = weights if weights is not None else load_weights(model_dir, torch.float32, device)
        self.A = [-torch.exp(self.w[f"layers.{i}.mixer.A_log"]) for i in range(N_LAYER)]

    def empty_state(self, batch: int) -> State:
        return State(
            torch.zeros(N_LAYER, batch, NHEADS, HEADDIM, D_STATE, device=self.device),
            torch.zeros(N_LAYER, batch, CONV_DIM, D_CONV - 1, device=self.device),
        )

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        h = rmsnorm(h, self.w["norm_f.weight"])
        return h @ self.w["embedding.weight"][:VOCAB].t()

    @torch.no_grad()
    def forward(self, tokens: torch.Tensor, state: State | None = None, positions=None, chunk: int = CHUNK,
                return_hidden: bool = False, lengths=None):
        Bsz, T = tokens.shape
        if state is None:
            state = self.empty_state(Bsz)
        pad = (-T) % chunk
        resid = self.w["embedding.weight"][tokens]
        valid = None
        if lengths is not None:
            lengths = torch.as_tensor(lengths, device=tokens.device)
            valid = (torch.arange(T, device=tokens.device)[None, :] < lengths[:, None]).to(resid.dtype)
            last3 = lengths[:, None] + torch.arange(D_CONV - 1, device=tokens.device)[None, :]
        new_ssm, new_conv = [], []
        h = None
        for i in range(N_LAYER):
            p = f"layers.{i}."
            resid = resid if h is None else resid + h
            x = rmsnorm(resid, self.w[p + "norm.weight"])
            zxbcdt = x @ self.w[p + "mixer.in_proj.weight"].t()
            z, xBC, dt = torch.split(zxbcdt, [D_INNER, CONV_DIM, NHEADS], dim=-1)
            xin = torch.cat([state.conv[i].transpose(1, 2), xBC], dim=1)
            if valid is None:
                new_conv.append(xin[:, -(D_CONV - 1):].transpose(1, 2).contiguous())
            else:
                g = xin.gather(1, last3[:, :, None].expand(-1, -1, CONV_DIM))
                new_conv.append(g.transpose(1, 2).contiguous())
            wconv = self.w[p + "mixer.conv1d.weight"]
            xBC = F.conv1d(xin.transpose(1, 2), wconv, self.w[p + "mixer.conv1d.bias"], groups=CONV_DIM)
            xBC = F.silu(xBC.transpose(1, 2))
            xs, Bm, Cm = torch.split(xBC, [D_INNER, D_STATE, D_STATE], dim=-1)
            dt = F.softplus(dt + self.w[p + "mixer.dt_bias"])
            if valid is not None:
                dt = dt * valid[..., None]
            xs = xs.reshape(Bsz, T, NHEADS, HEADDIM)
            Bh = Bm[:, :, None, :].expand(Bsz, T, NHEADS, D_STATE)
            Ch = Cm[:, :, None, :].expand(Bsz, T, NHEADS, D_STATE)
            Xd = xs * dt[..., None]
            Ad = self.A[i] * dt
            if pad:
                Xd, Ad, Bh, Ch = (F.pad(t, (0, 0) * (t.dim() - 2) + (0, pad)) for t in (Xd, Ad, Bh, Ch))
            y, fin = ssd_chunked(Xd, Ad, Bh, Ch, chunk, initial_states=state.ssm[i])
            new_ssm.append(fin)
            y = y[:, :T] + xs * self.w[p + "mixer.D"][:, None]
            y = y.reshape(Bsz, T, D_INNER)
            y = rmsnorm(y * F.silu(z), self.w[p + "mixer.norm.weight"])
            h = y @ self.w[p + "mixer.out_proj.weight"].t()
        resid = resid + h
        if positions is not None:
            resid = resid[:, positions]
        st = State(torch.stack(new_ssm), torch.stack(new_conv))
        return (resid if return_hidden else self.logits(resid)), st

    @torch.no_grad()
    def step(self, tokens: torch.Tensor, state: State):
        Bsz = tokens.shape[0]
        resid = self.w["embedding.weight"][tokens]
        h = None
        for i in range(N_LAYER):
            p = f"layers.{i}."
            resid = resid if h is None else resid + h
            x = rmsnorm(resid, self.w[p + "norm.weight"])
            zxbcdt = x @ self.w[p + "mixer.in_proj.weight"].t()
            z, xBC, dt = torch.split(zxbcdt, [D_INNER, CONV_DIM, NHEADS], dim=-1)
            win = torch.cat([state.conv[i], xBC[:, :, None]], dim=-1)
            state.conv[i].copy_(win[:, :, 1:])
            wconv = self.w[p + "mixer.conv1d.weight"][:, 0, :]
            xBC = F.silu((win * wconv).sum(-1) + self.w[p + "mixer.conv1d.bias"])
            xs, Bm, Cm = torch.split(xBC, [D_INNER, D_STATE, D_STATE], dim=-1)
            dt = F.softplus(dt + self.w[p + "mixer.dt_bias"])
            dA = torch.exp(dt * self.A[i])
            xs = xs.reshape(Bsz, NHEADS, HEADDIM)
            S = state.ssm[i]
            S.mul_(dA[:, :, None, None]).add_((dt[:, :, None] * xs)[..., None] * Bm[:, None, None, :])
            y = (S * Cm[:, None, None, :]).sum(-1) + xs * self.w[p + "mixer.D"][:, None]
            y = rmsnorm(y.reshape(Bsz, D_INNER) * F.silu(z), self.w[p + "mixer.norm.weight"])
            h = y @ self.w[p + "mixer.out_proj.weight"].t()
        return self.logits(resid + h)

    @torch.no_grad()
    def forward_packed(self, tokens: torch.Tensor, cu_seqlens: list[int]):
        outs, states = [], []
        for a, b in zip(cu_seqlens[:-1], cu_seqlens[1:]):
            lg, st = self.forward(tokens[None, a:b])
            outs.append(lg[0])
            states.append(st)
        return torch.cat(outs), states


def _check(model_dir: str) -> None:
    torch.manual_seed(0)
    m = Mamba2Ref(model_dir)
    tol = 1e-3
    toks = torch.randint(0, VOCAB, (2, 40))
    full, st_full = m.forward(toks, chunk=16)
    st = m.empty_state(2)
    rec = torch.stack([m.step(toks[:, j], st) for j in range(40)], 1)
    assert (full - rec).abs().max() < tol, "chunked and recurrent forms disagree"
    assert (st_full.ssm - st.ssm).abs().max() < tol and (st_full.conv - st.conv).abs().max() < tol
    a, sa = m.forward(toks[:, :25], chunk=16)
    b, _ = m.forward(toks[:, 25:], state=sa, chunk=16)
    assert (torch.cat([a, b], 1) - full).abs().max() < tol, "continuing from a saved state disagrees"
    pad = toks.clone()
    pad[1, 30:] = 0
    lg, sp = m.forward(pad, chunk=16, lengths=[40, 30])
    _, s30 = m.forward(toks[1:, :30], chunk=16)
    assert (sp.ssm[:, 1] - s30.ssm[:, 0]).abs().max() < tol and (sp.conv[:, 1] - s30.conv[:, 0]).abs().max() < tol
    packed, _ = m.forward_packed(torch.cat([toks[0, :17], toks[1, :23]]), [0, 17, 40])
    alone = torch.cat([m.forward(toks[:1, :17])[0][0], m.forward(toks[1:, :23])[0][0]])
    assert (packed - alone).abs().max() < tol
    print("mamba2_ref.py: recurrent, chunked, continued, padded and packed forms agree")


if __name__ == "__main__":
    import sys
    if "--check" in sys.argv:
        _check(sys.argv[sys.argv.index("--check") + 1] if len(sys.argv) > sys.argv.index("--check") + 1
               else "/workspace/models/mamba2-1.3b")
