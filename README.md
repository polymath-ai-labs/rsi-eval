# RSI-Eval

Open-source samples of 6 research and ML engineering tasks from [RSI-Eval](https://rsieval.ai/) by [Polymath](https://www.polymathlabs.ai/): 2 pre-training, 2 post-training, and 2 model inference tasks (out of 25 tasks on the official leaderboard).

## Tasks

| Task | Category | Agent Budget | Agent Env | Verifier Env | Driver Floor |
|---|---|---:|---|---|---|
| [`corrupted-text-pretraining`](tasks/corrupted-text-pretraining) | Pre-training | 6 h | 1× H100 · 16 vCPU · 64 GiB | 1× H100 · 16 vCPU · 64 GiB | CUDA 12.6 (≥ R560) |
| [`distillation-efficiency`](tasks/distillation-efficiency) | Pre-training | 3 h | 1× H100 · 8 vCPU · 64 GiB | 1× H100 · 8 vCPU · 64 GiB | CUDA 12.6 (≥ R560) |
| [`multilingual-adaptation-retention`](tasks/multilingual-adaptation-retention) | Post-training | 6 h | 1× H100 · 4 vCPU · 16 GiB | 1× H100 · 4 vCPU · 16 GiB | CUDA 12.8 (≥ R570) |
| [`adaptive-depth-decoding`](tasks/adaptive-depth-decoding) | Post-training | 6 h | 1× H100 · 16 vCPU · 64 GiB | 1× H100 · 16 vCPU · 64 GiB | CUDA 12.6 (≥ R560) |
| [`batched-state-space-generation`](tasks/batched-state-space-generation) | Inference | 3 h | 1× H100 · 16 vCPU · 64 GiB | 1× H100 · 16 vCPU · 64 GiB | CUDA 12.8 (≥ R570) |
| [`qwen25vl-concurrent-decode`](tasks/qwen25vl-concurrent-decode) | Inference | 3 h | 1× H100 · 16 vCPU · 192 GiB | 1× H100 · 16 vCPU · 96 GiB | CUDA 13.0 (≥ R580) |

## Task Structure

Each task in [`tasks/`](tasks/) follows Harbor task schema 1.4, with oracle solutions removed due to Elo scoring:

```text
tasks/<task-id>/
├── task.toml
├── instruction.md
├── environment/
└── tests/
```

## Hardware & Build Requirements

- **GPU:** One NVIDIA H100 per task. Use an H100 SXM5 80 GB to reproduce benchmark timings.
- **Drivers:** See minimum versions in the task table. `qwen25vl-concurrent-decode` requires CUDA 13.0, driver R580+, and support for CUDA VMM POSIX file descriptor export and Unix socket file descriptor passing.
- **Builds:** Agent and verifier images build from the included Dockerfiles. First-time builds download approximately 1–18 GB of public models and datasets per image.

## Contribute

Help expand RSI-Eval. We’re looking for researchers and engineers to turn real-world ML research problems into benchmark tasks.

[Express interest](https://docs.google.com/forms/d/e/1FAIpQLScjzJ2jR7ec_4fH3_aQDPHX_jAF6dd9Swncvqm6-Nh66Ie--Q/viewform). If you have feedback or want to contribute, contact [info@polymathlabs.ai](mailto:info@polymathlabs.ai).
