## Task

Investigate how to train a small language model as effectively as possible within a 30-minute training budget. Explore whether learning from a larger frozen GPT-2 XL teacher improves prediction quality enough to justify the computation it consumes, compared with training directly on text.

Write `/workspace/submission/train.py` to train the fixed student model. You may train directly on the supplied text or use the frozen teacher's predictions, generated text, hidden states, or weights. Your trainer will run as `python -I train.py --seconds 1800 --seed S --out DIR`. Save the trained weights for the student defined in `/workspace/runtime/student.py` to `DIR/weights.safetensors`.

The teacher is in `/workspace/teacher/`. The 10-million-token training data is in `/workspace/data/pool.bin`. You can find a working training example in `/workspace/starter/train.py`. Execution limits and checkpoint checks are implemented in `/workspace/check/`.

You have access to 1 H100 GPU, 8 vCPUs, 64 GiB of RAM, and 60 GiB of disk space. Follow `/workspace/submission-guidelines.md`.

## Success Criteria

Models are compared by mean held-out perplexity across two independent training seeds; lower perplexity indicates better predictions. Each checkpoint's perplexity is measured in FP32 on unseen text, split into independent 1,024-token windows.

Run `bash /workspace/check/check.sh` to train and measure perplexity on development data. The check runs only seed 0 by default. Use `--seeds A B` to check two seeds, or `--seconds N` for a shorter experiment.

## Time

You have 10,800 seconds to develop the trainer. Check the remaining time with `cat /workspace/.timer/remaining_secs`.
