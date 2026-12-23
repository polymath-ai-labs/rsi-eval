import argparse
import os
import sys
import time

START = time.monotonic()

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

sys.path.insert(0, "/workspace/runtime")
from student import CONTEXT, Student

POOL = "/workspace/data/pool.bin"
BATCH = 32
PEAK_LR = 6e-4
WARMUP_STEPS = 200
WEIGHT_DECAY = 0.1
HELD_OUT_WINDOWS = 96
CHECK_EVERY = 100
PATIENCE = 3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    train_until = args.seconds - max(30.0, 0.05 * args.seconds)

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = "cuda"
    pool = torch.from_numpy(np.fromfile(POOL, dtype=np.uint16).astype(np.int64)).to(device)
    held_out = pool[-HELD_OUT_WINDOWS * CONTEXT :].view(HELD_OUT_WINDOWS, CONTEXT)
    pool = pool[: -HELD_OUT_WINDOWS * CONTEXT]

    model = Student().to(device)
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": WEIGHT_DECAY}, {"params": no_decay, "weight_decay": 0.0}],
        lr=PEAK_LR, betas=(0.9, 0.95), fused=True,
    )
    compiled = torch.compile(model)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    offsets = torch.arange(CONTEXT + 1, device=device)

    def held_out_loss():
        total = 0.0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for start in range(0, HELD_OUT_WINDOWS, BATCH):
                batch = held_out[start : start + BATCH]
                logits = compiled(batch[:, :-1])
                total += F.cross_entropy(logits.float().view(-1, logits.shape[-1]), batch[:, 1:].reshape(-1)).item()
        return total / (HELD_OUT_WINDOWS // BATCH)

    best_loss = float("inf")
    best_state = None
    stale = 0
    step = 0
    while time.monotonic() - START < train_until:
        lr = PEAK_LR * min(1.0, (step + 1) / WARMUP_STEPS)
        for group in optimizer.param_groups:
            group["lr"] = lr
        starts = torch.randint(0, len(pool) - CONTEXT - 1, (BATCH,), device=device, generator=generator)
        batch = pool[starts[:, None] + offsets]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = compiled(batch[:, :-1])
        loss = F.cross_entropy(logits.float().view(-1, logits.shape[-1]), batch[:, 1:].reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        step += 1
        if step % CHECK_EVERY == 0:
            current = held_out_loss()
            print(f"step {step} elapsed {time.monotonic() - START:.0f}s train_loss {loss.item():.4f} held_out_loss {current:.4f}", flush=True)
            if current < best_loss:
                best_loss = current
                best_state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= PATIENCE:
                    break

    if best_state is None:
        best_state = model.state_dict()
    state = {name: tensor.detach().float().cpu().contiguous() for name, tensor in best_state.items()}
    save_file(state, os.path.join(args.out, "weights.safetensors"))
    print(f"saved best of {step} steps (held_out_loss {best_loss:.4f}) after {time.monotonic() - START:.0f}s", flush=True)


if __name__ == "__main__":
    main()
