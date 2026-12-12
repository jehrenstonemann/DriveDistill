# DriveDistill · SimLingo

Distill a compact driving policy and a separate post-hoc commentary model from
[SimLingo](https://github.com/RenzKa/simlingo). This backend supports offline
driving distillation, correction on student-visited CARLA states, and language
distillation with offline and student-prefix KL supervision.

## Installation

Use Linux, Python 3.10 and a CUDA-capable PyTorch environment. From this directory:

```bash
conda env create -f environment.yaml
conda activate drivedistill-simlingo
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
```

Alternatively, install `requirements.txt` for training or `requirements-carla.txt`
for CARLA evaluation. Install the CARLA 0.9.15 simulator separately. The frozen
InternVL2 teacher uses FlashAttention; run `pip install flash-attn==2.7.0.post2 --no-build-isolation` after PyTorch, with a matching CUDA toolkit. The former
machine-specific FlashAttention and Triton Git links are not required.

Data and weights are supplied separately. Obtain the SimLingo dataset, its bucket
metadata, the original teacher checkpoint and its Hugging Face model assets
following the upstream project. Preserve the checkpoint's configuration beside
its weights. No datasets, checkpoints or evaluation outputs are bundled here. Only the
driving/commentary prompt templates are retained; upstream DriveLM QA augmentation
corpora are not used by the release presets and are supplied separately if needed.

## Training

Use absolute paths. The offline corpus root must contain `data/simlingo/...`;
`SIMLINGO_BUCKET_PATH` identifies its bucket metadata directory.

```bash
export SIMLINGO_OFFLINE_DATA_PATH=/path/to/offline-corpus
export SIMLINGO_BUCKET_PATH=/path/to/buckets
export SIMLINGO_TEACHER_CKPT=/path/to/teacher/checkpoints/epoch.ckpt
python -m simlingo_base_training.train_distill experiment=distill_custom_timm
```

The driving preset uses GT, visual, query and waypoint loss weights of
**1.0, 0.5, 0.5 and 1.0**, respectively, for 30 epochs. For student-visited action
correction, see [ON_POLICY_TRAJECTORY_DISTILLATION.md](ON_POLICY_TRAJECTORY_DISTILLATION.md).
For commentary training, see [LANGUAGE_DISTILLATION.md](LANGUAGE_DISTILLATION.md).
Set `enable_wandb=false` on training commands to disable Weights & Biases.
Hydra saves the resolved configuration with each run; retain it with checkpoints.

## Evaluation

```bash
export CARLA_ROOT=/path/to/CARLA_0.9.15
export SIMLINGO_STUDENT_CKPT=/path/to/student/checkpoints/last.ckpt
bash eval.sh
```

`eval.sh` evaluates the 220 bundled benchmark routes sequentially. Set `ROUTE_PATH`
to a directory of route XML files to select a subset, and `OUT_ROOT` to set the
output location. The evaluator starts its own CARLA instance; reserve distinct
`PORT` and `TM_PORT` values for concurrent runs. Set `SIMLINGO_BASE_HYDRA_CONFIG`
to the saved `.hydra/config.yaml` when evaluating a custom architecture. To add
commentary, set `SIMLINGO_LANGUAGE_CKPT` to the language checkpoint; the driving
path remains frozen and separate. Profiling utilities are in `tools/`.

## Validation and attribution

```bash
CUDA_VISIBLE_DEVICES='' python -m unittest discover -s tests -v
```

These CPU tests check correction losses, sampling, commentary isolation and
checkpoint selection. They do not establish CARLA scores or GPU latency.

The implementation builds on SimLingo and uses the bundled
[Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive) evaluator. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), [LICENSE](LICENSE) and
[LICENCE_Dataset](LICENCE_Dataset) for attribution and applicable licenses.
