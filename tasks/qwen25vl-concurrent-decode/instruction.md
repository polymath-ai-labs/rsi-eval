## Task

Speed up text generation for concurrent image-and-text requests using Qwen2.5-VL-7B-Instruct on one H100. Optimize decoding from prepared attention caches for requests with different context lengths while preserving the required token fidelity. Use the fixed model weights at `/workspace/models/qwen2.5-vl-7b/`.

Place your optimized decode worker and supporting source files in `/workspace/submission/vlm_decode/`. Implement `load()` and `decode_batch(handle, states, max_new_tokens)` in `api.py` using the interfaces defined in `/workspace/starter/vlm_decode/api.py`. You may include `build.sh` in the package.

Each entry in `states` is a dictionary with three fields.

- `layers` is a list of 28 `(keys, values)` pairs, one per layer. Each tensor in a pair has shape `[1, 4, seq_len, 128]` and uses BF16.
- `rope_offset` is an integer scalar giving the position of the first generated token.
- `first_token` is the integer ID of the first output token generated during prefill.

Return one list of token IDs per request in request order. Each list must begin with `first_token` and contain exactly `max_new_tokens` tokens without early stopping.

Support batch sizes of 1–32 with mixed context lengths. The four main traffic profiles generate 128 tokens per request.

- A batch size of 4 uses one low-resolution image per request.
- Batch sizes of 8 and 16 use 2–5 images and roughly 2,100–5,400 context tokens per request.
- A batch size of 32 uses 3–5 images and roughly 4,600–7,900 context tokens per request.

Your implementation must also support new multimodal requests.

You have access to 1 H100 GPU, 16 vCPUs, 192 GiB of RAM, and 100 GiB of disk space. Follow `/workspace/submission-guidelines.md`.

## Success Criteria

Outputs must meet the token-fidelity requirements in `/workspace/submission-guidelines.md`. Performance is measured by the geometric mean of the throughput ratios across the four traffic profiles; higher ratios are better. Each profile has one warm-up batch followed by three measured batches. Every batch runs in a fresh process. Each profile's throughput is the median across the three measured batches. The throughput ratio is your median divided by the starter's median on the same batches.

Run `bash /workspace/check/check.sh full --clean` for source build, all profiles, intermediate batch sizes, and fidelity. Use the full check to establish compliance with all fidelity requirements. Diagnostic file-transfer timing is not comparable to the GPU-mapped full run.

## Time

You have 10,800 seconds. Check remaining time with `cat /workspace/.timer/remaining_secs`.
