from __future__ import annotations

import os
from collections import OrderedDict

import torch

from .model import Mamba2
from .sampler import Sampler
from .text import TokenBytes

MAX_SEQS = 128
SHORT_PROMPT = 512
PAD_BATCH = 32
PREFILL_CHUNK = 2048
BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128)
EOS = 0


def _seed_bits(seed: int) -> int:
    seed &= (1 << 64) - 1
    return seed - (1 << 64) if seed >= (1 << 63) else seed


class _Seq:
    __slots__ = ("req", "slot", "tokens", "buf", "stops", "maxlen")

    def __init__(self, req, slot):
        self.req = req
        self.slot = slot
        self.tokens = []
        self.buf = bytearray()
        self.stops = [s.encode("utf-8") for s in req.stop]
        self.maxlen = max((len(s) for s in self.stops), default=0)


class Engine:
    def __init__(self, model_dir: str, device="cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.dev = torch.device(device)
        self.model = Mamba2(model_dir, MAX_SEQS, self.dev)
        self.sampler = Sampler(self.dev)
        self.text = TokenBytes(os.path.join(model_dir, "tokenizer.json"))

    def warmup(self):
        m = self.model
        if self.dev.type != "cuda":
            return
        m.capture(BUCKETS)
        tok = torch.zeros(2, 64, dtype=torch.int64, device=self.dev)
        sl = torch.tensor([0, 1], device=self.dev)
        m.prefill(tok, sl, valid=torch.ones_like(tok, dtype=torch.bool))
        m.prefill(torch.zeros(1, PREFILL_CHUNK, dtype=torch.int64, device=self.dev), sl[:1])
        lg = m.decode(tok[:, 0], sl)
        self.sampler.sample(lg, sl, sl)
        torch.cuda.synchronize()

    def _push(self, seq: _Seq, tok: int) -> bool:
        seq.tokens.append(tok)
        r = seq.req
        if r.eos_stops and tok == EOS:
            return True
        if seq.stops:
            b = self.text.bytes[tok]
            seq.buf += b
            tail = bytes(seq.buf[-(seq.maxlen + len(b)):])
            if any(s in tail for s in seq.stops):
                return True
        return len(seq.tokens) >= r.max_new_tokens

    def _finish(self, seq: _Seq, channel):
        channel.emit(seq.req.id, seq.tokens)
        channel.finish(seq.req.id)

    @torch.no_grad()
    def run(self, requests, channel):
        m, dev = self.model, self.dev
        groups = OrderedDict()
        for r in requests:
            groups.setdefault(tuple(r.prompt), []).append(r)
        queue = list(groups.values())
        free = list(range(MAX_SEQS))[::-1]
        active: dict[int, _Seq] = {}

        def start(groups, logits):
            seqs, rows = [], []
            for j, group in enumerate(groups):
                first = group_slot.pop(id(group))
                for k, r in enumerate(group):
                    slot = first if k == 0 else free.pop()
                    if k:
                        m.copy_state(first, slot)
                    seqs.append(_Seq(r, slot))
                    rows.append(j)
            seeds = torch.tensor([_seed_bits(s.req.seed) for s in seqs], device=dev)
            pos = torch.zeros(len(seqs), dtype=torch.int64, device=dev)
            rows = torch.tensor(rows, device=dev)
            toks = self.sampler.sample(logits[rows], seeds, pos).tolist()
            for s, t in zip(seqs, toks):
                if self._push(s, t):
                    self._finish(s, channel)
                    free.append(s.slot)
                else:
                    active[s.slot] = s

        group_slot = {}
        while queue or active:
            while queue and len(free) >= len(queue[0]):
                if len(queue[0][0].prompt) <= SHORT_PROMPT:
                    batch, need = [], 0
                    while (queue and len(batch) < PAD_BATCH and len(queue[0][0].prompt) <= SHORT_PROMPT
                           and need + len(queue[0]) <= len(free)):
                        g = queue.pop(0)
                        batch.append(g)
                        need += len(g)
                    T = max(len(g[0].prompt) for g in batch)
                    tok = torch.zeros(len(batch), T, dtype=torch.int64)
                    valid = torch.zeros(len(batch), T, dtype=torch.bool)
                    for j, g in enumerate(batch):
                        p = g[0].prompt
                        tok[j, T - len(p):] = torch.as_tensor(p, dtype=torch.int64)
                        valid[j, T - len(p):] = True
                    slots = []
                    for g in batch:
                        group_slot[id(g)] = free.pop()
                        slots.append(group_slot[id(g)])
                    logits = m.prefill(tok.to(dev), torch.tensor(slots, device=dev), valid.to(dev))
                    start(batch, logits)
                else:
                    g = queue.pop(0)
                    slot = free.pop()
                    group_slot[id(g)] = slot
                    p = torch.as_tensor(g[0].prompt, dtype=torch.int64, device=dev)
                    sl = torch.tensor([slot], device=dev)
                    for a in range(0, p.shape[0], PREFILL_CHUNK):
                        logits = m.prefill(p[None, a:a + PREFILL_CHUNK], sl, fresh=(a == 0))
                    start([g], logits)
            if not active:
                continue
            seqs = list(active.values())
            slots = torch.tensor([s.slot for s in seqs], device=dev)
            last = torch.tensor([s.tokens[-1] for s in seqs], device=dev)
            pos = torch.tensor([len(s.tokens) for s in seqs], device=dev)
            seeds = torch.tensor([_seed_bits(s.req.seed) for s in seqs], device=dev)
            logits = m.decode(last, slots)
            nxt = self.sampler.sample(logits, seeds, pos).tolist()
            for s, t in zip(seqs, nxt):
                if self._push(s, t):
                    self._finish(s, channel)
                    del active[s.slot]
                    free.append(s.slot)


def serve(channel, model_dir: str, gpu_mem_limit_gib: float):
    engine = Engine(model_dir)
    engine.warmup()
    requests = channel.poll()
    engine.run(requests, channel)
