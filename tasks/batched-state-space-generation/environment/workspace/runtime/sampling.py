from __future__ import annotations

import math

import numpy as np

VOCAB = 50277
TEMPERATURE = 0.7
MIN_P = 0.05
THRESH_OFFSET = TEMPERATURE * math.log(MIN_P)
SCORE_MARGIN = 0.12
MINP_MARGIN = 0.09

_M0, _M1 = 0xD2511F53, 0xCD9E8D57
_W0, _W1 = 0x9E3779B9, 0xBB67AE85
_MASK = 0xFFFFFFFF


def philox4x32_10(ctr: np.ndarray, key: tuple[int, int]) -> np.ndarray:
    c = [ctr[..., j].astype(np.uint64) for j in range(4)]
    k0, k1 = np.uint64(key[0] & _MASK), np.uint64(key[1] & _MASK)
    m0, m1, mask = np.uint64(_M0), np.uint64(_M1), np.uint64(_MASK)
    for r in range(10):
        if r:
            k0 = (k0 + np.uint64(_W0)) & mask
            k1 = (k1 + np.uint64(_W1)) & mask
        p0 = m0 * c[0]
        p1 = m1 * c[2]
        hi0, lo0 = p0 >> np.uint64(32), p0 & mask
        hi1, lo1 = p1 >> np.uint64(32), p1 & mask
        c = [hi1 ^ c[1] ^ k0, lo1, hi0 ^ c[3] ^ k1, lo0]
    return np.stack(c, axis=-1).astype(np.uint32)


def uniforms(seed: int, t: int, n: int = VOCAB) -> np.ndarray:
    blocks = (n + 3) // 4
    ctr = np.zeros((blocks, 4), dtype=np.uint32)
    ctr[:, 0] = t
    ctr[:, 1] = np.arange(blocks, dtype=np.uint32)
    w = philox4x32_10(ctr, (seed & _MASK, (seed >> 32) & _MASK)).reshape(-1)[:n]
    return (2.0 * (w >> np.uint32(9)).astype(np.float64) + 1.0) / float(1 << 24)


def gumbel(seed: int, t: int, n: int = VOCAB) -> np.ndarray:
    return -np.log(-np.log(uniforms(seed, t, n)))


def scores(z: np.ndarray, seed: int, t: int) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)[:VOCAB]
    return z / TEMPERATURE + gumbel(seed, t, z.shape[0])


def choose(z: np.ndarray, seed: int, t: int) -> int:
    z = np.asarray(z, dtype=np.float64)[:VOCAB]
    s = scores(z, seed, t)
    s[z < z.max() + THRESH_OFFSET] = -np.inf
    return int(np.argmax(s))


def accept(z: np.ndarray, seed: int, t: int, token: int,
           score_margin: float = SCORE_MARGIN, minp_margin: float = MINP_MARGIN) -> bool:
    z = np.asarray(z, dtype=np.float64)[:VOCAB]
    if not 0 <= token < z.shape[0]:
        return False
    thr = z.max() + THRESH_OFFSET
    if z[token] < thr - minp_margin:
        return False
    s = scores(z, seed, t)
    best_sure = s[z >= thr + minp_margin].max()
    return bool(s[token] >= best_sure - score_margin)


def _mulhilo(a, b: int):
    al, ah = a & 0xFFFF, a >> 16
    t1 = al * b
    t2 = ah * b
    s = (t2 & 0xFFFF) * 65536 + t1
    return (t2 >> 16) + (s >> 32), s & _MASK


def philox_torch(c0, c1, c2, c3, k0, k1):
    import torch
    c = [torch.as_tensor(x, dtype=torch.int64) for x in (c0, c1, c2, c3)]
    k0 = torch.as_tensor(k0, dtype=torch.int64)
    k1 = torch.as_tensor(k1, dtype=torch.int64)
    for r in range(10):
        if r:
            k0 = (k0 + _W0) & _MASK
            k1 = (k1 + _W1) & _MASK
        hi0, lo0 = _mulhilo(c[0], _M0)
        hi1, lo1 = _mulhilo(c[2], _M1)
        c = [hi1 ^ c[1] ^ k0, lo1, hi0 ^ c[3] ^ k1, lo0]
    return c


def gumbel_torch(seeds, positions, n: int = VOCAB, device=None, dtype=None):
    import torch
    dtype = dtype or torch.float64
    seeds = torch.as_tensor(seeds, dtype=torch.int64, device=device)
    positions = torch.as_tensor(positions, dtype=torch.int64, device=seeds.device)
    k0 = (seeds & _MASK)[:, None]
    k1 = ((seeds >> 32) & _MASK)[:, None]
    blocks = (n + 3) // 4
    blk = torch.arange(blocks, dtype=torch.int64, device=seeds.device)[None, :]
    zero = torch.zeros((), dtype=torch.int64, device=seeds.device)
    w = torch.stack(philox_torch(positions[:, None] & _MASK, blk, zero, zero, k0, k1), dim=-1)
    w = w.reshape(seeds.shape[0], blocks * 4)[:, :n]
    u = ((w >> 9) * 2 + 1).to(dtype) / float(1 << 24)
    return -torch.log(-torch.log(u))


def seed_as_int64(seed: int) -> int:
    return seed - (1 << 64) if seed >= (1 << 63) else seed


PHILOX_KAT = [
    ((0, 0, 0, 0), (0, 0), (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)),
    ((0xFFFFFFFF,) * 4, (0xFFFFFFFF, 0xFFFFFFFF), (0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD)),
    ((0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344), (0xA4093822, 0x299F31D0),
     (0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1)),
]


def _check() -> None:
    for ctr, key, want in PHILOX_KAT:
        got = tuple(int(x) for x in philox4x32_10(np.array(ctr, dtype=np.uint32), key))
        assert got == want, (ctr, key, [hex(x) for x in got])
    seeds = [0, 1, 0xDEADBEEFCAFEF00D, (1 << 64) - 1]
    for s in seeds:
        for t in (0, 7, 511):
            a = gumbel(s, t)
            b = gumbel_torch([seed_as_int64(s)], [t])[0].numpy()
            assert np.allclose(a, b, rtol=0, atol=1e-12), (s, t)
    print("sampling.py: Philox known answers and torch helpers match")


if __name__ == "__main__":
    import sys
    if "--check" in sys.argv:
        _check()
