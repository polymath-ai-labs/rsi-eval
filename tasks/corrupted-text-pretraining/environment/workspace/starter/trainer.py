import argparse
import math
import os
import sys
import time

T0 = time.time()
sys.path.insert(0, "/workspace/runtime")

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from model import CONTEXT, GPT

SAFETY_SECONDS = 150
BATCH = 256
LR = 1.5e-3
WARMUP = 200


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--seconds", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    gen = np.random.default_rng(a.seed)
    data = torch.from_numpy(np.fromfile(os.path.join(a.corpus, "corpus.bin"), dtype=np.uint8).astype(np.int64))
    model = GPT().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.1, fused=True)
    step_fn = torch.compile(model)
    offsets = torch.arange(CONTEXT + 1)
    stop_at = T0 + a.seconds - SAFETY_SECONDS
    train_start = time.time()
    span = stop_at - train_start
    step = 0
    while time.time() < stop_at:
        progress = (time.time() - train_start) / span
        lr = LR * min(1.0, (step + 1) / WARMUP) * (0.1 + 0.45 * (1 + math.cos(math.pi * min(progress, 1.0))))
        for group in opt.param_groups:
            group["lr"] = lr
        starts = torch.from_numpy(gen.integers(0, len(data) - CONTEXT - 1, BATCH))
        batch = data[starts[:, None] + offsets].cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = step_fn(batch[:, :-1])
        loss = F.cross_entropy(logits.float().reshape(-1, 256), batch[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 1000 == 0:
            print(f"step {step} loss {loss.item():.4f} elapsed {time.time() - T0:.0f}s", flush=True)
        step += 1
    state = {k: v.detach().float().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(state, os.path.join(a.out, "final.safetensors"))
    print(f"done: {step} steps, {time.time() - T0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
