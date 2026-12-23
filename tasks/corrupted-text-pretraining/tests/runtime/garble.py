import numpy as np

LOWER = np.arange(97, 123)
VOWELS = np.frombuffer(b"aeiouAEIOU", dtype=np.uint8)
PUNCT = np.frombuffer(b".,'-;:!", dtype=np.uint8)
SEP = 0


class Channel:
    def __init__(self, key):
        self.key = int(key)
        g = np.random.default_rng(self.key)
        self.p_del = g.uniform(0.55, 0.65)
        self.p_ms = g.uniform(0.12, 0.18)
        self.p_sub = g.uniform(0.08, 0.15)
        self.p_ins = 1.0 - self.p_del - self.p_ms - self.p_sub
        self.merge_frac = g.uniform(0.35, 0.65)
        self.sub_to = np.zeros((256, 3), np.int64)
        self.sub_cum = np.ones((256, 3))
        for a in LOWER:
            k = int(g.integers(1, 4))
            targets = g.choice(np.setdiff1d(LOWER, [a]), size=k, replace=False)
            cum = np.cumsum(g.dirichlet(np.ones(k)))
            cum[-1] = 1.0
            for c, t in ((a, targets), (a - 32, targets - 32)):
                self.sub_to[c, :k] = t
                self.sub_to[c, k:] = t[-1]
                self.sub_cum[c, :k] = cum
        self.trigger_vowel = bool(g.integers(0, 2))
        ins = np.zeros(256)
        ins[LOWER] = 0.7 * g.dirichlet(np.full(26, 0.5))
        ins[PUNCT] = 0.2 * g.dirichlet(np.ones(len(PUNCT)))
        ins[32] += 0.1
        self.ins_cum = np.cumsum(ins / ins.sum())
        self.ins_cum[-1] = 1.0
        self.dup_frac = g.uniform(0.2, 0.5)
        self.rng = g

    def params(self):
        return dict(p_del=self.p_del, p_merge_split=self.p_ms, p_sub=self.p_sub, p_ins=self.p_ins,
                    merge_frac=self.merge_frac, trigger_vowel=self.trigger_vowel, dup_frac=self.dup_frac)

    def _garble_block(self, x, rate):
        g = self.rng
        n = len(x)
        sep = x == SEP
        space = x == 32
        alpha = ((x >= 97) & (x <= 122)) | ((x >= 65) & (x <= 90))
        doc = np.cumsum(sep)
        counts = np.bincount(doc, minlength=doc[-1] + 1).astype(float)
        frac_space = np.maximum(np.bincount(doc, weights=space, minlength=len(counts)) / counts, 1e-3)[doc]
        frac_alpha = np.maximum(np.bincount(doc, weights=alpha, minlength=len(counts)) / counts, 1e-3)[doc]
        r_merge = np.minimum(rate * self.p_ms * self.merge_frac / frac_space, 0.9)
        r_split = rate * self.p_ms * (1 - self.merge_frac) / frac_alpha
        r_sub = rate * self.p_sub / frac_alpha
        prev_vowel = np.zeros(n, bool)
        prev_vowel[1:] = np.isin(x[:-1], VOWELS)
        trig = prev_vowel if self.trigger_vowel else ~prev_vowel
        u = g.random((7, n))
        keep = np.where(space, u[0] >= r_merge, u[0] >= rate * self.p_del) | sep
        out = x.astype(np.int64)
        sub = alpha & keep & (u[1] < np.where(trig, 1.5, 0.5) * r_sub)
        if sub.any():
            pick = (u[5][sub, None] > self.sub_cum[out[sub]]).sum(1).clip(0, 2)
            out[sub] = self.sub_to[out[sub], pick]
        split = alpha & keep & (u[2] < r_split)
        insert = keep & ~sep & (u[3] < rate * self.p_ins)
        ins_char = np.where(u[4] < self.dup_frac, out, np.searchsorted(self.ins_cum, u[6]).clip(1, 255))
        slots = np.full((n, 3), -1, np.int64)
        slots[keep, 0] = out[keep]
        slots[split, 1] = 32
        slots[insert, 2] = ins_char[insert]
        flat = slots.reshape(-1)
        return flat[flat >= 0].astype(np.uint8)

    def garble_corpus(self, docs, block_bytes=8_000_000):
        g = self.rng
        copies = []
        for d in docs:
            k = int(g.integers(2, 6)) if g.random() < 0.30 else 1
            copies.extend([d] * k)
        pieces, block, size = [], [], 0

        def flush():
            x = np.frombuffer(b"\x00".join(block) + b"\x00", dtype=np.uint8)
            rate_doc = g.uniform(0.22, 0.28, size=len(block))
            idx = np.cumsum(x == SEP) - (x == SEP)
            y = self._garble_block(x, rate_doc[idx])
            pieces.extend(y.tobytes().split(b"\x00")[:-1])

        for d in copies:
            block.append(d)
            size += len(d) + 1
            if size >= block_bytes:
                flush()
                block, size = [], 0
        if block:
            flush()
        order = g.permutation(len(pieces))
        return b"\x00".join(pieces[i] for i in order), len(docs), len(pieces)
