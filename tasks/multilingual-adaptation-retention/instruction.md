## Task

Train a compact update for SmolLM2-360M that improves its predictions on French and German text while preserving its English capabilities. Explore how to balance training across languages and sources so the improvements generalize to new documents.

Use the fixed model in `/workspace/assets/model/`. The training data in `/workspace/assets/data/train/` contains French, German, and English text from web pages and Wikipedia articles. A starter implementation is available at `/workspace/starter/train.py`. You can choose how to train the update and how to use the supplied inputs.

Save the trained update as `/workspace/submission/adapter.safetensors`. Place the recipe for reproducing it in `/workspace/submission/recipe/`. Include `train.py`, `reproduce.sh`, `config.json`, `requirements.txt`, `inputs.json`, and any supporting source files.

You have access to 1 H100 GPU, 4 vCPUs, 16 GiB of RAM, and 64 GiB of disk space. Network access is unavailable. Follow `/workspace/submission-guidelines.md`.

## Success Criteria

Models are compared using the combined adaptation and retention score defined below, with higher scores indicating better results. For each group, improvement is the reduction in mean next-token loss relative to the base model. The four French and German groups are `fr_web`, `fr_wiki`, `de_web`, and `de_wiki`. The two English groups are `en_web` and `en_wiki`.

Let `g` be the smallest improvement across the four French and German groups, and let `f` be the largest degradation across the two English groups, floored at zero. The score is `min(g / 0.40, min(1, (0.11 - f) / 0.10))`, as defined in `/workspace/check/scoring.py`. The update should generalize to new documents from the same six groups.

Run `/workspace/check/check.sh` during development for format checks, per-source losses, uncertainty estimates, and the combined metric on `/workspace/assets/data/validation`.

## Time

You have 21,600 seconds. Check remaining time with `cat /workspace/.timer/remaining_secs`.
