# Language distillation

This repository supports the complete two-stage RT-VLA pipeline:

1. train or select a compact driving student;
2. freeze that driver and distill a separate commentary language model from
   SimLingo.

The implementation was integrated from `wangdefa/stack_ncsa` at revision
`7f862a07e2e7501563770defdc1feb679cb1b31e`. Generated crash reports and
machine-specific debug launchers from that branch are intentionally not part of
the integration.

## Architecture

`LanguageDistillModel` freezes the Stage-1 driver. Its 512-dimensional vision
tokens are compressed to 64 learned tokens by a two-layer Perceiver. Frozen
driving-adaptor features and the compressed vision prefix are projected to the
1,024-dimensional language space. A 14-layer `x-small-qwen` Llama then learns
commentary with teacher forcing and optional KL targets from the SimLingo
teacher. Generation uses a KV cache.

The deployed runtime keeps driving and commentary separate. Driving actions are
computed from the original, uncompressed Stage-1 vision tokens. The Perceiver
path is used only to condition commentary. Enabling language therefore does not
replace the driving path whose closed-loop score was validated.

## Required inputs

Large data and checkpoints are not committed to Git. Supply:

- a Stage-1 driving student checkpoint (`SIMLINGO_STUDENT_CKPT`);
- the frozen SimLingo teacher checkpoint (`SIMLINGO_TEACHER_CKPT`);
- the SimLingo offline training corpus (`SIMLINGO_OFFLINE_DATA_PATH`);
- its bucket metadata (`SIMLINGO_BUCKET_PATH`);
- commentary labels mirroring the dataset's `data/simlingo/...` hierarchy
  (`SIMLINGO_LANGUAGE_LABEL_ROOT`).

The language checkpoint used for integration testing was
`/work/hdd/bgpb/zhua/lang_distill/outputs/true_523/checkpoints/epoch=009.ckpt`.
It is a DeepSpeed Stage-2 directory and is not included in the repository.

## Training

### Final six-objective framework

The final checkpoint composes the following training stages:

1. Four offline driving objectives: ground-truth waypoint supervision, vision
   feature distillation, query-feature distillation, and teacher-waypoint
   distillation.
2. On-policy action distillation on student-visited CARLA states, yielding the
   selected step-2,400 driver with an 87.0761 driving score.
3. Language training with teacher-forced commentary CE and offline teacher KL,
   plus token-level on-policy KL along greedily generated student commentary
   prefixes.

The last stage freezes the selected driving student. Its checkpoint therefore
packages the action policy from stages 1-2 together with the language branch
from stage 3; language gradients cannot change the validated driving outputs.
Use `experiment=distill_language_on_policy` for this final stage. The plain
`distill_language` preset remains the offline-only language ablation.

Set the required paths, activate the project environment, and run:

```bash
export SIMLINGO_STUDENT_CKPT=/path/to/driving/checkpoint
export SIMLINGO_TEACHER_CKPT=/path/to/teacher/checkpoint
export SIMLINGO_OFFLINE_DATA_PATH=/path/to/data/root
export SIMLINGO_BUCKET_PATH=/path/to/buckets
export SIMLINGO_LANGUAGE_LABEL_ROOT=/path/to/language/labels

python -u -m simlingo_base_training.train_distill_language \
  experiment=distill_language_on_policy
```

Hydra overrides can change batch size, GPU count, maximum steps, checkpoint
frequency, KL weights, and Perceiver dimensions. Keep the architecture in the
checked-in configuration when loading the reported epoch-9 checkpoint.

## Closed-loop inference

`start_eval.py` accepts both checkpoints. For example:

```bash
python -u start_eval.py \
  --mode student \
  --out-root /path/to/eval_results \
  --route-path leaderboard/data/bench2drive_split \
  --checkpoint /path/to/driving/checkpoint \
  --language-checkpoint /path/to/language/checkpoint \
  --language-max-new-tokens 20 \
  --language-attention sdpa \
  --seeds 42
```

The agent records the most recent generated commentary in its metric JSON. With
no `--language-checkpoint`, the existing vision-only agent behavior is unchanged.

## Inference benchmark

The reproducible benchmark accepts a recorded CARLA frame and measurement:

```bash
python -u tools/benchmark_on_policy_language_inference.py \
  --driving-checkpoint /path/to/driving/checkpoint \
  --language-checkpoint /path/to/language/checkpoint \
  --driving-config simlingo_base_training/config/experiment/distill_custom_timm.yaml \
  --sample-rgb /path/to/rgb/0050.jpg \
  --sample-measurement /path/to/measurements/0050.json.gz \
  --max-new-tokens 20 \
  --attention-implementation sdpa \
  --output /path/to/result.json
```

The final same-GPU run on an NVIDIA A100-SXM4-40GB produced:

| Model path | Parameters | GFLOPs/frame | Peak allocated VRAM | FPS |
|---|---:|---:|---:|---:|
| SimLingo teacher, vision+language | 957.20M | 13,234.41 | 5.03 GB | 1.02 |
| DriveDistill, vision only | 137.63M | 361.50 | 0.338 GB | 58.60 |
| DriveDistill, vision+language | 535.22M | 434.55 | 1.135 GB | 3.508 |

The benchmark synchronizes GPU-resident model inference and excludes image
decode, CPU preprocessing, host-to-device transfer, PID control, and CARLA.
Language paths greedily generate exactly 20 tokens with EOS stopping disabled,
so every model receives the same generation workload. GFLOPs are estimates for
operators supported by `torch.profiler(with_flops=True)`, using the same
estimator for every row. Peak VRAM is PyTorch peak allocated memory with model
weights resident. Absolute timings should only be compared within the same
hardware and profiler protocol.

## Validation boundaries

The step-2,400 driving checkpoint scored 87.0761 on the 220-route, seed-42
vision-only benchmark. The integrated runtime preserves that action-computation
path, but a complete Vision+Language table row should still report its own
closed-loop run and commentary-quality evaluation. In the checkpoint smoke test,
the direct vision-only and language-enabled speed-waypoint and route tensors had
a maximum absolute difference of exactly 0.0. The epoch-9 language weights
were trained with an earlier frozen Stage-1 student; replacing that student with
step 2,400 is supported for inference, but its commentary quality must be
measured rather than assumed.
