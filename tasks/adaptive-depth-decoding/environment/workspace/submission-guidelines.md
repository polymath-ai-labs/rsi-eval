## Submission Guidelines

- Keep the fixed decoder and base architecture. Changes to the model must be expressed through the supported configuration and weight format.
- Provide exactly two regular files, with no links: a configuration of at most 64 KiB and weights of at most 600 MiB. They must pass the format and finite-value checks in `depthkit.py`.
- Against the original BF16 model on its fixed greedy continuations, each of the eight workload types must reach at least 97% top-token agreement and mean `KL(original || adapted)` of at most 0.05 nats, and every scored logit must be finite. Missing any of these makes the submission invalid.
- Work offline without network access.
