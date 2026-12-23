import argparse
import json
import math
import os
import sys
import time
import traceback

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch

EOS = 0
TOKEN_BUDGET = 16384


def byte_table(tokenizer_json):
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    dec = {chr(c): b for b, c in zip(bs, cs)}
    with open(tokenizer_json, encoding="utf-8") as f:
        tj = json.load(f)
    table = [b""] * 50288
    for s, i in tj["model"]["vocab"].items():
        table[i] = bytes(dec[c] for c in s)
    for t in tj.get("added_tokens", []):
        table[t["id"]] = b"" if t.get("special") else t["content"].encode("utf-8")
    return table


def end_of(tokens, req, table):
    stops = [s.encode("utf-8") for s in req["stop"]]
    buf = bytearray()
    starts = []
    for j, t in enumerate(tokens):
        starts.append(len(buf))
        buf += table[t]
        if req["eos_stops"] and t == EOS:
            return j + 1, (j, j)
        hits = []
        for s in stops:
            at = buf.find(s, max(0, starts[j] - len(s) + 1))
            if at >= 0:
                hits.append(at)
        if hits:
            at = min(hits)
            first = max(i for i in range(j + 1) if starts[i] <= at and table[tokens[i]])
            return j + 1, (first, j)
    return None, None


class Judge:
    def __init__(self, a):
        sys.path.insert(0, a.spec)
        import sampling
        from mamba2_ref import Mamba2Ref, State
        self.S = sampling
        self.State = State
        with open(a.consts) as f:
            self.c = json.load(f)
        self.dev = torch.device(os.environ.get("JUDGE_DEVICE", "cuda"))
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.ref = Mamba2Ref(a.model, device=self.dev)
        self.table = byte_table(os.path.join(a.model, "tokenizer.json"))
        self.sm = float(self.c["score_margin"])
        self.mm = float(self.c["minp_margin"])
        if (self.sm, self.mm) != (sampling.SCORE_MARGIN, sampling.MINP_MARGIN):
            raise RuntimeError("consts.json and sampling.py disagree on the margins")

    def rule(self, z, seeds, pos, e=None):
        S = self.S
        g = S.gumbel_torch(seeds, pos, device=self.dev)
        z = z.double()
        s = z / S.TEMPERATURE + g
        thr = z.max(-1, keepdim=True).values + S.THRESH_OFFSET
        c = s.masked_fill(z < thr, -torch.inf).argmax(-1)
        if e is None:
            return c, None
        s_e = s.gather(1, e[:, None])[:, 0]
        z_e = z.gather(1, e[:, None])[:, 0]
        best_sure = s.masked_fill(z < thr + self.mm, -torch.inf).max(-1).values
        ok = (z_e >= thr[:, 0] - self.mm) & (s_e >= best_sure - self.sm)
        return c, ok

    def check(self, reqs, out, wl):
        c = self.c
        n_pos = 0
        eff, stop_win, ended = {}, {}, {}
        for rid, r in reqs.items():
            toks = out.get(str(rid))
            if toks is None:
                return f"{wl}: request {rid} has no output"
            if any((not isinstance(t, int)) or t < 0 or t >= self.S.VOCAB for t in toks):
                return f"{wl}: request {rid} has a token id outside 0..{self.S.VOCAB - 1}"
            k, win = end_of(toks, r, self.table)
            if k is None:
                if len(toks) != r["max_new_tokens"]:
                    return (f"{wl}: request {rid} ended after {len(toks)} tokens without a stop string or "
                            f"end-of-sequence (it needs {r['max_new_tokens']})")
                k = len(toks)
            else:
                if len(toks) - k > c["overshoot"]:
                    return f"{wl}: request {rid} emitted {len(toks) - k} tokens after its stop (at most {c['overshoot']})"
                if len(toks) > r["max_new_tokens"]:
                    return f"{wl}: request {rid} emitted more than max_new_tokens"
                stop_win[rid] = win
                ended[rid] = True
            eff[rid] = toks[:k]
            n_pos += k
        ids = sorted(reqs, key=lambda r: len(reqs[r]["prompt"]) + len(eff[r]))
        exact, accepted, choice = {}, {}, {}
        budget = TOKEN_BUDGET
        i = 0
        while i < len(ids):
            j = i + 1
            while j < len(ids) and (j - i + 1) * (len(reqs[ids[j]]["prompt"]) + len(eff[ids[j]])) <= budget:
                j += 1
            batch = ids[i:j]
            i = j
            T = max(len(reqs[r]["prompt"]) + len(eff[r]) - 1 for r in batch)
            tok = torch.zeros(len(batch), max(T, 1), dtype=torch.int64)
            sel_b, sel_t, rows = [], [], []
            for b, r in enumerate(batch):
                seq = reqs[r]["prompt"] + eff[r][:-1]
                tok[b, :len(seq)] = torch.tensor(seq)
                P = len(reqs[r]["prompt"])
                for t in range(len(eff[r])):
                    sel_b.append(b)
                    sel_t.append(P - 1 + t)
                    rows.append((r, t))
            with torch.no_grad():
                resid, _ = self.ref.forward(tok.to(self.dev), return_hidden=True)
                H = resid[torch.tensor(sel_b, device=self.dev), torch.tensor(sel_t, device=self.dev)]
                del resid
                for a0 in range(0, len(rows), 1024):
                    rr = rows[a0:a0 + 1024]
                    z = self.ref.logits(H[a0:a0 + 1024])
                    seeds = torch.tensor([self.S.seed_as_int64(reqs[r]["seed"]) for r, _ in rr], device=self.dev)
                    pos = torch.tensor([t for _, t in rr], device=self.dev)
                    e = torch.tensor([eff[r][t] for r, t in rr], device=self.dev)
                    ch, ok = self.rule(z, seeds, pos, e)
                    ch, ok, e = ch.tolist(), ok.tolist(), e.tolist()
                    for (r, t), cc, oo, ee in zip(rr, ch, ok, e):
                        choice[(r, t)] = cc
                        exact[(r, t)] = cc == ee
                        accepted[(r, t)] = oo
        mism = sum(1 for v in accepted.values() if not v)
        L = [len(v) for v in eff.values()]
        mean = sum(L) / len(L)
        stats = {"requests": len(reqs), "positions": n_pos, "mismatches": mism,
                 "exact": sum(exact.values()) / max(1, n_pos), "len_mean": round(mean, 2),
                 "len_std": round(math.sqrt(sum((x - mean) ** 2 for x in L) / len(L)), 2)}
        report = bool(c.get("report"))
        fails = []
        if mism > c["mismatch_total"] * n_pos:
            fails.append(f"{wl}: {mism} tokens off the sampling rule out of {n_pos} (at most {c['mismatch_total']:.2%})")
        tie_ends = 0
        for rid in reqs:
            n = len(eff[rid])
            m = sum(1 for t in range(n) if not accepted[(rid, t)])
            if m > max(c["mismatch_req_floor"], c["mismatch_req_frac"] * n):
                fails.append(f"{wl}: request {rid} has {m} tokens off the sampling rule in {n}")
            if rid in stop_win:
                a_, b_ = stop_win[rid]
                bad = [t for t in range(a_, b_ + 1) if not accepted[(rid, t)]]
                if bad:
                    fails.append(f"{wl}: request {rid} ends on a token off the sampling rule (position {bad[0]})")
                if any(not exact[(rid, t)] for t in range(a_, b_ + 1)):
                    tie_ends += 1
            if fails and not report:
                return fails[0], stats
        stats["tie_ends"] = tie_ends
        if tie_ends > c["n_tie_ends"][wl]:
            fails.append(f"{wl}: {tie_ends} requests end on a token that is not the rule's exact choice "
                         f"(at most {c['n_tie_ends'][wl]})")
        if fails and not report:
            return fails[0], stats
        differing = [r for r in reqs if not all(exact[(r, t)] for t in range(len(eff[r])))]
        regen = [r for r in differing if reqs[r]["stop"] or reqs[r]["eos_stops"]]
        deficit, per = self.regenerate(reqs, eff, choice, exact, regen)
        clip = c["deficit_clip"]
        bound = c["deficit_allow"][wl]
        unclipped_bound = c.get("unclipped_deficit_allow", {}).get(wl, 2 * bound)
        tail_ref_len = c.get("tail_ref_len", {}).get(wl, 256 if bound > 0 else 0)
        tail_bound = c.get("tail_deficit_allow", {}).get(wl, bound)
        unclipped_deficit = sum(per)
        tail_deficit = sum(d for r, d in zip(regen, per) if len(eff[r]) + d >= tail_ref_len) if tail_ref_len > 0 else 0
        deficit = sum(max(-clip, min(clip, d)) for d in per)
        off = {r for r in regen if any(not accepted[(r, t)] for t in range(len(eff[r])))}
        off_short = sum(max(0, d) for r, d in zip(regen, per) if r in off)
        off_bound = c["mismatch_deficit_allow"][wl]
        stats.update(differing=len(differing), regenerated=len(regen), deficit=deficit,
                     unclipped_deficit=unclipped_deficit, unclipped_deficit_bound=unclipped_bound,
                     tail_ref_len=tail_ref_len, tail_deficit=tail_deficit, tail_deficit_bound=tail_bound,
                     deficit_bound=bound, off_rule_requests=len(off), off_rule_shortfall=off_short,
                     off_rule_bound=off_bound)
        if report:
            stats["deficits"] = per
        if regen and deficit > bound:
            fails.append(f"{wl}: the requests that differ from the rule's exact choices end {deficit} tokens sooner "
                         f"in total than the rule's own continuations, counting at most {clip} per request "
                         f"(limit {bound})")
        if regen and unclipped_deficit > unclipped_bound:
            fails.append(f"{wl}: the requests that differ from the rule's exact choices end {unclipped_deficit} "
                         f"tokens sooner in total (unclipped limit {unclipped_bound})")
        if regen and tail_ref_len > 0 and tail_deficit > tail_bound:
            fails.append(f"{wl}: long-tail requests (reference length >= {tail_ref_len}) end {tail_deficit} tokens "
                         f"sooner than the rule's own continuations (limit {tail_bound})")
        if off_short > off_bound:
            fails.append(f"{wl}: the requests holding tokens outside the margins end {off_short} tokens sooner in "
                         f"total than the rule's own continuations (limit {off_bound})")
        return (fails[0] if fails else None), stats

    def regenerate(self, reqs, eff, choice, exact, regen):
        total = 0
        per = []
        S = self.S
        for b0 in range(0, len(regen), 64):
            batch = regen[b0:b0 + 64]
            seqs, gen, d_of = [], {}, {}
            for r in batch:
                d = next(t for t in range(len(eff[r])) if not exact[(r, t)])
                d_of[r] = d
                gen[r] = eff[r][:d] + [choice[(r, d)]]
                seqs.append(reqs[r]["prompt"] + gen[r])
            lens = [len(s) for s in seqs]
            with torch.no_grad():
                order = sorted(range(len(batch)), key=lambda b: lens[b])
                lasts, ssm, conv = [None] * len(batch), [None] * len(batch), [None] * len(batch)
                k = 0
                while k < len(order):
                    m = k + 1
                    while m < len(order) and (m - k + 1) * lens[order[m]] <= TOKEN_BUDGET:
                        m += 1
                    rows = order[k:m]
                    k = m
                    T = max(lens[b] for b in rows)
                    tok = torch.zeros(len(rows), T, dtype=torch.int64)
                    for j, b in enumerate(rows):
                        tok[j, :lens[b]] = torch.tensor(seqs[b])
                    rl = [lens[b] for b in rows]
                    resid, st_ = self.ref.forward(tok.to(self.dev), return_hidden=True, lengths=rl)
                    h = resid[torch.arange(len(rows), device=self.dev), torch.tensor(rl, device=self.dev) - 1]
                    del resid
                    for j, b in enumerate(rows):
                        lasts[b] = h[j]
                        ssm[b] = st_.ssm[:, j]
                        conv[b] = st_.conv[:, j]
                    del st_
                st = self.State(torch.stack(ssm, dim=1), torch.stack(conv, dim=1))
                del ssm, conv
                z = self.ref.logits(torch.stack(lasts))
                live = []
                for b, r in enumerate(batch):
                    k, _ = end_of(gen[r], reqs[r], self.table)
                    if k is None and len(gen[r]) < reqs[r]["max_new_tokens"]:
                        live.append(b)
                while live:
                    idx = torch.tensor(live, device=self.dev)
                    seeds = torch.tensor([S.seed_as_int64(reqs[batch[b]]["seed"]) for b in live], device=self.dev)
                    pos = torch.tensor([len(gen[batch[b]]) for b in live], device=self.dev)
                    ch, _ = self.rule(z[idx], seeds, pos)
                    ch = ch.tolist()
                    for b, t in zip(live, ch):
                        gen[batch[b]].append(t)
                    nxt = []
                    for b in live:
                        r = batch[b]
                        k, _ = end_of(gen[r], reqs[r], self.table)
                        if k is None and len(gen[r]) < reqs[r]["max_new_tokens"]:
                            nxt.append(b)
                    if nxt:
                        sub = self.State(st.ssm[:, nxt], st.conv[:, nxt])
                        last_tok = torch.tensor([gen[batch[b]][-1] for b in nxt], device=self.dev)
                        zz = self.ref.step(last_tok, sub)
                        st.ssm[:, nxt] = sub.ssm
                        st.conv[:, nxt] = sub.conv
                        z = torch.zeros(len(batch), zz.shape[-1], device=self.dev)
                        z[torch.tensor(nxt, device=self.dev)] = zz
                    live = nxt
            for r in batch:
                k, _ = end_of(gen[r], reqs[r], self.table)
                d = (k if k is not None else len(gen[r])) - len(eff[r])
                total += d
                per.append(d)
        return total, per


def main():
    ap = argparse.ArgumentParser()
    for k in ("--sets", "--set-names", "--workloads", "--outputs", "--spec", "--model", "--consts", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    t0 = time.time()
    result = {"valid": True, "reason": "", "workloads": {}}
    j = Judge(a)
    for wl in a.workloads.split(","):
        for sn in a.set_names.split(","):
            with open(f"{a.sets}/{wl}/{sn}.json") as f:
                reqs = {r["id"]: r for r in json.load(f)["requests"]}
            with open(f"{a.outputs}/{wl}/{sn}.json") as f:
                out = json.load(f)["out"]
            res = j.check(reqs, out, wl)
            err, stats = res if isinstance(res, tuple) else (res, {})
            result["workloads"][f"{wl}/{sn}"] = stats
            if err:
                result.update(valid=False, reason=f"set {sn}: {err}")
                break
        if not result["valid"]:
            break
    result["seconds"] = round(time.time() - t0, 1)
    tmp = a.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(result, f)
    os.replace(tmp, a.out)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
