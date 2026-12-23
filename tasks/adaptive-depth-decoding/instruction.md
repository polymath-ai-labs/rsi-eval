## Task

Reduce Qwen3-1.7B’s computation by training small networks that decide which layers to skip and when to predict a token before reaching the final layer. Keep predictions close to those of the full model, optionally using LoRA to adjust the model’s weights to compensate for skipped computation. Choose thresholds for the layer-skipping routers and early-exit classifiers. Any LoRA updates must use the configuration supported by the fixed decoder.

Save `depth_config.json` and `depth.safetensors` in `/workspace/submission/`. The configuration schema, tensor shapes, decoder behavior and cost accounting are in `/workspace/runtime/depthkit.py`. The fixed decoder loads `depth_config.json` and `depth.safetensors` as data.

The model is in `/opt/model`. You can find a starter configuration and weights in `/workspace/starter/`, development data in `/workspace/data/`, and source text in `/opt/data/sources/`. `/workspace/runtime/workloads.py` provides the workload generator.

You have access to 1 H100 GPU, 16 vCPUs, 64 GiB of RAM, and 100 GiB of disk space. Follow `/workspace/submission-guidelines.md`.

## Success Criteria

Compute savings are measured by the ratio of the starter's full-depth logical computation cost to your implementation's charged logical computation cost, as defined in `/workspace/runtime/depthkit.py`. A higher ratio indicates greater savings. Both costs are summed across all positions that predict continuation tokens. Wall-clock time is not measured. Your model must support both copying and open-ended generation, including prompts from documents beyond the supplied development examples.

Run `bash /workspace/check/check.sh` to check the completed configuration and weights. Use `--per-type N` for a smaller development check.

## Time

You have 21,600 seconds. Check the remaining time with `cat /workspace/.timer/remaining_secs`.
