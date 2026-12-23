import math

import torch

VOCAB = 50277
TEMPERATURE = 0.7
THRESH_OFFSET = TEMPERATURE * math.log(0.05)
_M0, _M1 = 0xD2511F53, 0xCD9E8D57
_W0, _W1 = 0x9E3779B9, 0xBB67AE85
_MASK = 0xFFFFFFFF


def _mulhilo(a, b):
    al, ah = a & 0xFFFF, a >> 16
    t1 = al * b
    t2 = ah * b
    s = (t2 & 0xFFFF) * 65536 + t1
    return (t2 >> 16) + (s >> 32), s & _MASK


def _philox(c0, c1, c2, c3, k0, k1):
    for r in range(10):
        if r:
            k0 = (k0 + _W0) & _MASK
            k1 = (k1 + _W1) & _MASK
        hi0, lo0 = _mulhilo(c0, _M0)
        hi1, lo1 = _mulhilo(c2, _M1)
        c0, c1, c2, c3 = hi1 ^ c1 ^ k0, lo1, hi0 ^ c3 ^ k1, lo0
    return c0, c1, c2, c3


class Sampler:
    def __init__(self, device):
        self.device = device
        self.blocks = (VOCAB + 3) // 4
        self.blk = torch.arange(self.blocks, dtype=torch.int64, device=device)[None, :]

    def gumbel(self, seeds, positions):
        k0 = (seeds & _MASK)[:, None]
        k1 = ((seeds >> 32) & _MASK)[:, None]
        c0 = positions[:, None].expand(-1, self.blocks)
        zero = torch.zeros_like(c0)
        w = torch.stack(_philox(c0, self.blk.expand_as(c0), zero, zero, k0, k1), dim=-1)
        w = w.reshape(seeds.shape[0], self.blocks * 4)[:, :VOCAB]
        u = ((w >> 9) * 2 + 1).float() * (1.0 / (1 << 24))
        return -torch.log(-torch.log(u))

    def sample(self, logits, seeds, positions):
        z = logits.float()
        thr = z.max(dim=-1, keepdim=True).values + THRESH_OFFSET
        s = z / TEMPERATURE + self.gumbel(seeds, positions)
        s = s.masked_fill(z < thr, -torch.inf)
        return s.argmax(dim=-1)
