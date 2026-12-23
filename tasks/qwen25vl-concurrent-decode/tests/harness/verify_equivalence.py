import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from prefill import build_inputs


def replay_one(model, processor, request, emitted_tokens, device):
    inputs = build_inputs(processor, request, device)
    with torch.inference_mode():
        out = model(**inputs, use_cache=True)
    cache = out.past_key_values
    logits = out.logits[:, -1, :]
    rope_deltas = int(out.rope_deltas.reshape(-1)[0].item())
    cur_pos = inputs["input_ids"].shape[1] + rope_deltas

    gaps, matches = [], []
    with torch.inference_mode():
        for token in emitted_tokens:
            best = logits.max(dim=-1)
            gap = (best.values - logits[:, token]).item()
            gaps.append(gap)
            matches.append(bool(best.indices.item() == token))
            pos = torch.tensor([[cur_pos]]).view(1, 1, 1).expand(3, 1, 1).to(device)
            step = model.model.language_model(input_ids=torch.tensor([[token]], device=device),
                                               position_ids=pos, past_key_values=cache, use_cache=True)
            logits = model.lm_head(step.last_hidden_state[:, -1, :])
            cache = step.past_key_values
            cur_pos += 1
    return {"gaps": gaps, "argmax_matches": matches}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--spec", required=True, help="JSON {'requests': [...], 'tokens': [[...], ...]}")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    t_load_start = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_dir, dtype=torch.bfloat16, device_map=device, local_files_only=True).eval()
    model.requires_grad_(False)
    processor = AutoProcessor.from_pretrained(args.model_dir, local_files_only=True)
    t_load = time.perf_counter() - t_load_start

    spec = json.loads(Path(args.spec).read_text())
    t_forward_start = time.perf_counter()
    records = [replay_one(model, processor, request, tokens, device)
               for request, tokens in zip(spec["requests"], spec["tokens"])]
    t_forward = time.perf_counter() - t_forward_start
    Path(args.output).write_text(json.dumps(records))
    print(f"TIMING verify_equivalence.py: model_load={t_load:.3f}s forward_total={t_forward:.3f}s "
          f"requests={len(spec['requests'])}", flush=True)


if __name__ == "__main__":
    main()
