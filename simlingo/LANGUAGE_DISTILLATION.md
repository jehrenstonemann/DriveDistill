# Language distillation

The driving student is frozen. A two-layer Perceiver compresses its visual
features into 64 queries for a separate 14-layer, 1,024-dimensional commentary
model. The driving path continues to consume the original visual features.

Set the data and teacher variables in the [README](README.md), then provide:

```bash
export SIMLINGO_STUDENT_CKPT=/path/to/driving-student/checkpoints/last.ckpt
export SIMLINGO_LANGUAGE_LABEL_ROOT=/path/to/commentary-labels
python -m simlingo_base_training.train_distill_language \
  experiment=distill_language_on_policy
```

Commentary labels mirror the corpus route hierarchy. The final language preset
uses CE **1.0**, offline teacher KL **0.8**, and on-policy teacher KL **1.0**, with
T=1 and a maximum of 30 generated student tokens. All three losses are additive;
on-policy KL queries the frozen teacher on greedy student-generated prefixes.
The preset runs 10 epochs. `experiment=distill_language` runs the offline language
stage alone (CE plus offline KL). The default language setup uses two GPUs;
set `gpus=1 strategy=auto` for a single-device run and adjust batch size for memory.

To continue language weights without replacing the frozen driver, set
`model.stage2_ckpt=/path/to/language/checkpoints/last.ckpt`. Preserve the resolved
Hydra configuration with the resulting checkpoint. At deployment set
`SIMLINGO_LANGUAGE_CKPT`; use `SIMLINGO_LANGUAGE_ATTENTION` (`sdpa` or `eager`) and
`SIMLINGO_LANGUAGE_MAX_NEW_TOKENS` to configure inference.
The regression tests verify that commentary does not change driving predictions.
