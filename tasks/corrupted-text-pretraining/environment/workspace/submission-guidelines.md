## Submission Guidelines

- Provide one regular UTF-8 file, `trainer.py`, of at most 65,536 bytes, including any embedded resources. No other package files accompany it.
- Each invocation starts in a fresh directory and must exit successfully within 1,800 seconds, including imports, preprocessing, compilation, training, and saving. Child processes end with the main process.
- Use at most 60 GiB of device memory, including other GPU processes. Keep the GPU otherwise idle.
- The output must be a regular safetensors file of at most 1 GiB, with exactly the keys and shapes of `GPT().state_dict()`, finite float32 tensors, and no architecture changes.
- Training runs offline and unprivileged, with non-Unix sockets (`AF_INET`/`AF_INET6`) blocked. `trainer.py` may read only the supplied corpus, model and corruption definitions, and installed packages, and must not read clean files or embed clean examples, channel keys, development artifacts, earlier runs, or pretrained weights. Using `/workspace/data/` for development evaluation, diagnostics, and tuning is allowed.
- Both graded runs must meet every constraint above; if either fails, the submission is invalid.
