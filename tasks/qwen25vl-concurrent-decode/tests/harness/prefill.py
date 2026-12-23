import argparse
import json
import time
from pathlib import Path

import torch


def build_inputs(processor, request, device):
    content = [{"type": "image", "image": path} for path in request["images"]]
    content.append({"type": "text", "text": request["question"]})
    messages = [{"role": "user", "content": content}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images = [__import__("PIL.Image", fromlist=["Image"]).open(path).convert("RGB")
              for path in request["images"]]
    kwargs = dict(text=[text], images=images, return_tensors="pt", return_mm_token_type_ids=True)
    if "min_pixels" in request:
        kwargs["min_pixels"] = request["min_pixels"]
    if "max_pixels" in request:
        kwargs["max_pixels"] = request["max_pixels"]
    inputs = processor(**kwargs)
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}


def prefill_one(model, processor, request, device):
    inputs = build_inputs(processor, request, device)
    prompt_len = inputs["input_ids"].shape[1]
    with torch.inference_mode():
        outputs = model(**inputs, use_cache=True)
    first_token = int(outputs.logits[:, -1, :].argmax(dim=-1).item())
    rope_deltas = int(outputs.rope_deltas.reshape(-1)[0].item())
    rope_offset = prompt_len + rope_deltas
    layers = [(layer.keys.detach().to("cpu", torch.bfloat16).contiguous(),
               layer.values.detach().to("cpu", torch.bfloat16).contiguous())
              for layer in outputs.past_key_values.layers]
    return {"layers": layers, "rope_offset": rope_offset, "first_token": first_token,
            "prompt_length": prompt_len}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--requests", required=True, help="JSON {'requests': [{'images': [...], 'question': ...}]}")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    t_load_start = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_dir, dtype=torch.bfloat16, device_map=device, local_files_only=True).eval()
    processor = AutoProcessor.from_pretrained(args.model_dir, local_files_only=True)
    t_load = time.perf_counter() - t_load_start

    spec = json.loads(Path(args.requests).read_text())
    t_forward_start = time.perf_counter()
    states = [prefill_one(model, processor, request, device) for request in spec["requests"]]
    t_forward = time.perf_counter() - t_forward_start
    torch.save({"requests": states}, args.output)
    Path(args.output).chmod(0o444)
    print(f"TIMING prefill.py: model_load={t_load:.3f}s forward_total={t_forward:.3f}s "
          f"requests={len(spec['requests'])}", flush=True)


if __name__ == "__main__":
    main()
