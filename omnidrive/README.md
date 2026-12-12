# DriveDistill · OmniDrive

Six-camera nuScenes distillation from the frozen
[OmniDrive](https://github.com/NVlabs/OmniDrive) teacher. A compact visual backbone
and transformer planner learn visual features, object/map carriers, ego state and
trajectories. A separate explanation head is trained with the driving network
frozen. On-policy language targets use refreshed student-generated prefixes.

## Environments and assets

Use Linux and Python 3.10. Create a dedicated student environment and install
`pip install -r requirements.txt` from this directory. Install the upstream
OmniDrive teacher and its checkpoint in a **separate upstream-compatible
environment**; its MMLab and model dependencies are not part of the student
requirements. Keep all teacher assets and datasets outside this source tree.

Supply raw nuScenes train/val data, maps and CAN-bus expansion, OmniDrive VQA
annotations, and the exact tokenizer used by the teacher's LLaMA language head.
The tokenizer vocabulary must match the teacher and student (32,000 tokens).
Set absolute paths:

```bash
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export NUSCENES_ROOT=/path/to/nuscenes
export NUSCENES_MANIFEST_DIR=/path/to/manifests
export OMNIDRIVE_REPO=/path/to/upstream/OmniDrive
export TEACHER_PYTHON=/path/to/teacher-env/bin/python
export TEACHER_CHECKPOINT=/path/to/teacher/iter_10548.pth
export OMNIDRIVE_TEACHER_CACHE=/path/to/driving-cache
export OMNIDRIVE_VQA_ROOT=/path/to/OmniDrive-VQA
export NUSCENES_LANGUAGE_TOKENIZER=/path/to/teacher-tokenizer
export NUSCENES_LANGUAGE_TEACHER_CACHE=/path/to/offline-language-cache
export OUTPUT_ROOT=/path/to/runs
```

## Offline driving

```bash
python -m simlingo_base_training.nuscenes.manifest \
  --data-root "$NUSCENES_ROOT" --output-dir "$NUSCENES_MANIFEST_DIR"
bash scripts/cache_teachers.sh driving
python -m simlingo_base_training.train_omnidrive_nuscenes \
  experiment=distill_omnidrive_nuscenes output_root="$OUTPUT_ROOT"
```

The paper preset runs 30 epochs with GT, visual, carrier, state and teacher-waypoint
weights all **1.0**. Teacher-waypoint weight ramps over the first 5% of training.
Caching includes visual targets and generated six-point plans at batch size one.
Do not use `--no-generate-planning` for this preset. Existing caches without these
targets must be regenerated; strict training rejects missing targets and invalid
plans. Teacher carrier query seeds are copied and frozen to align carriers.

## Offline and on-policy language

```bash
export NUSCENES_STAGE1_CKPT=/path/to/driving-run/checkpoints/last.ckpt
bash scripts/cache_teachers.sh language
python -m simlingo_base_training.train_nuscenes_language \
  experiment=nuscenes_language output_root="$OUTPUT_ROOT"
export ON_POLICY_INIT_CKPT=/path/to/offline-language-run/checkpoints/last.ckpt
python -m simlingo_base_training.train_nuscenes_on_policy
```

Offline language training runs **12 epochs**, with CE **1.0** and KL **0.1**.
On-policy language training runs **2 epochs**, with CE **1.0** and KL **0.1**;
student prefixes and teacher logits are refreshed between epochs. T=1 and the
cache retains top-64 teacher tokens plus residual probability mass. Only the
on-policy KL coefficient ramps over the first 10% of the full on-policy phase; refreshing prefixes does
not restart the ramp.
The driving policy stays frozen throughout language training. OmniDrive has no
on-policy action stage in this open-loop nuScenes implementation.

`ON_POLICY_EPOCHS` and `ON_POLICY_REFRESH_EPOCHS` override the two-epoch/one-epoch
schedule. Round metadata prevents incompatible continuation. Use a fresh output
name (`TRAIN_RUN_NAME`) for changed settings. Training commands accept
`enable_wandb=false`; on-policy runs use the normal Hydra preset.

## Evaluation and profiling

Preserve each checkpoint's resolved `.hydra/config.yaml`:

```bash
export NUSCENES_STAGE1_CKPT=/path/to/driving-run/checkpoints/last.ckpt
python -m simlingo_base_training.predict_nuscenes \
  --config /path/to/driving-run/.hydra/config.yaml \
  --checkpoint "$NUSCENES_STAGE1_CKPT" --output /path/to/predictions.json
python -m simlingo_base_training.eval_nuscenes \
  --predictions /path/to/predictions.json --data-root "$NUSCENES_ROOT" \
  --manifest "$NUSCENES_MANIFEST_DIR/val.jsonl" --require-complete \
  --output /path/to/metrics.json
python -m simlingo_base_training.eval_nuscenes_language \
  --config /path/to/language-run/.hydra/config.yaml \
  --checkpoint /path/to/language-run/checkpoints/last.ckpt \
  --output /path/to/commentary.jsonl
```

`benchmark_nuscenes_latency.py --help` describes teacher/student profiling;
run it as a package module in the respective environment. FLOP profiling is
opt-in (`--measure-flops`); ordinary latency runs avoid its extra work.

```bash
CUDA_VISIBLE_DEVICES='' python -m unittest discover -s tests -v
```

CPU tests cover sparse KL, strict teacher targets, paper presets and refreshed
on-policy rounds. They do not revalidate paper scores or hardware latency.
See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
