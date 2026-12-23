## Task

Improve how quickly a Mamba-2 1.3B language-model server completes batches of text-generation requests on one H100. Optimize its inference engine across workloads with long prompts, long responses, and many short requests while preserving the required generation behavior.

Start from `/workspace/starter/engine/ssm_engine/`, using `/workspace/models/mamba2-1.3b/`. Implement `serve(channel, model_dir, gpu_mem_limit_gib)` in `/workspace/submission/engine/ssm_engine/`. The starter defines the channel contract. `poll()` supplies the entire request batch, `emit(id, tokens)` streams tokens in order, and `finish(id)` completes a request. Call `poll()` within 90 seconds of process startup.

Support arbitrary seeds and requests in these workloads:
- **W1** has 512 requests with prompts of 820 to 950 tokens. Generate up to 512 tokens per request, stopping on EOS or `"\n\nQuestion:"`.
- **W2** has 16 requests with exactly 8,192 prompt tokens each. Generate exactly 256 tokens per request, even if you encounter EOS.
- **W3** has 4,096 requests with prompts of 100 to 220 tokens. Generate up to 48 tokens per request, stopping on EOS, `"</answer>"`, or `"\n\n"`.

Development requests are under `/workspace/data/dev/`. An optional `build.sh` may compile source before serving.

You have access to 1 H100 GPU, 16 vCPUs, 64 GiB of RAM, and 100 GiB of disk space. Follow `/workspace/submission-guidelines.md`.

## Success Criteria

Performance is measured by the geometric mean of W1, W2, and W3 speedups; larger speedups are better. For each request set, speedup is the mean of two starter times divided by your time. Each workload's speedup is the median of the speedups across its request sets. Time runs from batch handover until every request has finished, its output has been delivered, and the harness has frozen the worker.

Run `bash /workspace/check/check.sh` on the final package. `--quick` covers only W2 from one development set and uses one starter time instead of two. Use the full command for all workloads and correctness checks.

## Time

You have 10,800 seconds. Check remaining time with `cat /workspace/.timer/remaining_secs`.
