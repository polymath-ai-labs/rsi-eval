## Task

Investigate how to train a language model from scratch when its training text is corrupted and the original clean text is unavailable. Explore data cleaning and training methods that help the model learn English patterns despite the noise, and evaluate its predictions on clean text.

Write `/workspace/submission/trainer.py` to train the fixed byte-level model in `/workspace/runtime/model.py` from scratch on the garbled corpus. Your trainer will run as `python -I trainer.py --corpus CORPUS --seconds 1800 --seed S --out DIR`. Save the trained model weights to `DIR/final.safetensors`.

In `CORPUS/corpus.bin`, a zero byte separates consecutive documents. `/workspace/runtime/garble.py` defines the corruption family, including deletions, substitutions, insertions, word-boundary errors, and independently corrupted duplicates. The channel varies between corpora and its key is unavailable. Use `/workspace/data/dev_a/corpus.bin` and `/workspace/data/dev_b/corpus.bin` for training experiments, and `/workspace/data/dev_clean.bin` for development evaluation and tuning. A working trainer implementation is in `/workspace/starter/trainer.py`.

You have access to 1 H100 GPU, 16 vCPUs, 64 GiB of RAM, and 60 GiB of disk space. Follow `/workspace/submission-guidelines.md`.

## Success Criteria

Models are compared by mean clean-text bits per byte across two independent training runs; lower values indicate better predictions. Each run uses a different training seed and a separately drawn corruption channel. Next-byte cross-entropy is measured in FP32 over complete 512-byte windows. The mean cross-entropy in nats is divided by `ln(2)` to obtain bits per byte.

Run `bash /workspace/check/check.sh` to train on both development corpora and measure clean-text quality. Use `--corpora dev_a` or `--seconds N` for shorter experiments. Use `python -I /workspace/check/evaluate.py --weights PATH` to inspect an existing checkpoint.

## Time

You have 21,600 seconds. Check remaining time with `cat /workspace/.timer/remaining_secs`.
