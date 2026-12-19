# DriveDistill

**A Unified Distillation Framework for Real-Time Autonomous Driving with Vision-Language-Action Models**

Xiangyu Huang, Zhenlin Hua, Qiaoan Shen, Han Zhou, Shounak Sural and Ragunathan Rajkumar

_Carnegie Mellon University_

<a href="https://drivedistill.github.io/" target="_blank" rel="noopener noreferrer"><img src="docs/assets/website-badge.svg" alt="Project website"></a> <a href="https://arxiv.org/abs/2612.21380" target="_blank" rel="noopener noreferrer"><img src="docs/assets/paper-badge.svg" alt="Paper"></a>

**Model release:** Code and pretrained checkpoints for all four student model variants will be released before **December 25, 2026**.

DriveDistill transfers driving and language capabilities from large VLA teachers
to compact students. It combines offline feature and trajectory distillation with
supervision on student-visited driving states and student-generated language
prefixes. A separate post-hoc commentary model learns to explain the scene while
the driving policy remains frozen.

| Backend | Teacher | Evaluation setting |
| --- | --- | --- |
| [SimLingo](simlingo/README.md) | SimLingo / InternVL2 | Closed-loop CARLA / Bench2Drive |
| [OmniDrive](omnidrive/README.md) | OmniDrive | Six-camera, open-loop nuScenes |

## Prerequisites

- Linux, Python 3.10, and an NVIDIA GPU for training and simulator evaluation.
- PyTorch 2.2.0 and torchvision 0.17.0, pinned in each backend's requirements.
  The requirements use CUDA 12.1 wheels; GPU extensions need a compatible CUDA
  toolkit and C++ compiler.
- Separate Python environments for the two backends. Both use the original
  `simlingo_base_training` package name, so run commands from the selected backend
  directory and put only that backend on `PYTHONPATH`.
- The datasets, frozen teacher assets and checkpoints listed below. These are
  supplied separately and are not included in this repository.

| Backend | Required assets |
| --- | --- |
| SimLingo | SimLingo offline corpus, bucket metadata, teacher checkpoint with its saved Hydra configuration, and pretrained teacher/backbone assets. Commentary training additionally needs the matching commentary labels. Closed-loop evaluation needs CARLA 0.9.15. |
| OmniDrive | Raw nuScenes train/val data, maps and CAN-bus expansion; OmniDrive VQA annotations; the teacher checkpoint and matching 32,000-token LLaMA tokenizer. Install the upstream OmniDrive teacher in its own compatible environment. |

Clone the repository:

```bash
git clone https://github.com/jehrenstonemann/DriveDistill.git
cd DriveDistill
```

For SimLingo, from a new shell at the repository root:

```bash
cd simlingo
conda env create -f environment.yaml
conda activate drivedistill-simlingo
python -m pip install flash-attn==2.7.0.post2 --no-build-isolation
export PYTHONPATH="$PWD"
```

For OmniDrive, from a separate shell at the repository root:

```bash
cd omnidrive
conda create -n drivedistill-omnidrive python=3.10 pip
conda activate drivedistill-omnidrive
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD"
```

The SimLingo environment includes its CARLA client dependencies; install the
simulator separately. OmniDrive's student requirements do not install the external
teacher's MMLab environment. Follow the [SimLingo setup](simlingo/README.md) or
[OmniDrive setup](omnidrive/README.md) for backend-specific asset preparation.

## Contents structure

```text
DriveDistill/
├── README.md
├── LICENSE
├── simlingo/
│   ├── simlingo_base_training/   # Student models, losses, configs and training
│   ├── simlingo_training/        # Frozen teacher and shared data interfaces
│   ├── team_code/               # CARLA student agent and rollout recorder
│   ├── Bench2Drive/             # Benchmark runtime and official route XMLs
│   ├── data/                    # Prompt templates and route selections
│   ├── scripts/on_policy/       # Action-correction training launcher
│   ├── tools/                   # Profiling, metrics and checkpoint selection
│   ├── tests/                   # CPU regression tests
│   └── eval.sh                  # Sequential closed-loop evaluation
└── omnidrive/
    ├── simlingo_base_training/   # nuScenes models, caching, training and metrics
    ├── scripts/cache_teachers.sh
    ├── tests/                   # CPU regression tests
    └── requirements.txt
```

Each backend also contains its own setup guide, dependency files and third-party
notices. Training outputs, caches, checkpoints and evaluation results are created
locally and are excluded from version control.

## Usage

Run each command from its backend directory with that backend's environment
active. Use absolute paths for external data, caches and checkpoints. Keep the
resolved `.hydra/config.yaml` with every trained checkpoint.

### SimLingo

Train the driving student with offline feature and waypoint supervision:

```bash
export SIMLINGO_OFFLINE_DATA_PATH=/path/to/offline-corpus
export SIMLINGO_BUCKET_PATH=/path/to/bucket-metadata
export SIMLINGO_TEACHER_CKPT=/path/to/teacher/checkpoints/epoch.ckpt

python -m simlingo_base_training.train_distill \
  experiment=distill_custom_timm
```

The corpus root must contain `data/simlingo/...`. The offline driving preset runs
for 30 epochs. Next, collect student rollouts on training routes and apply
on-policy action correction using the
[action-distillation guide](simlingo/ON_POLICY_TRAJECTORY_DISTILLATION.md):

```bash
# After collecting and validating correction data and setting the guide's paths:
bash scripts/on_policy/train.sh
```

Freeze the selected driver and train the commentary model:

```bash
export SIMLINGO_STUDENT_CKPT=/path/to/driving-run/checkpoints/last.ckpt
export SIMLINGO_LANGUAGE_LABEL_ROOT=/path/to/commentary-labels

python -m simlingo_base_training.train_distill_language \
  experiment=distill_language_on_policy
```

The final language preset runs for 10 epochs and combines CE, offline KL and
on-policy KL. It uses two GPUs by default; set `gpus=1 strategy=auto` and adjust
batch size for a single-device run. See the
[language guide](simlingo/LANGUAGE_DISTILLATION.md) for label layout, offline-only
training and language checkpoint continuation.

### OmniDrive

Configure the data, external teacher and cache locations:

```bash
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

Build the manifests, cache teacher targets and train the driver for 30 epochs:

```bash
python -m simlingo_base_training.nuscenes.manifest \
  --data-root "$NUSCENES_ROOT" --output-dir "$NUSCENES_MANIFEST_DIR"
bash scripts/cache_teachers.sh driving
python -m simlingo_base_training.train_omnidrive_nuscenes \
  experiment=distill_omnidrive_nuscenes output_root="$OUTPUT_ROOT"
```

The cache command includes visual targets and generated six-point plans. Training
requires every enabled teacher target and rejects incomplete plans or missing
caches. Teacher carrier query seeds are copied and frozen to align scene carriers.

Train language with the driver frozen: 12 offline epochs, followed by 2 on-policy
epochs with teacher-labeled student prefixes refreshed between epochs.

```bash
export NUSCENES_STAGE1_CKPT=/path/to/driving-run/checkpoints/last.ckpt
bash scripts/cache_teachers.sh language
python -m simlingo_base_training.train_nuscenes_language \
  experiment=nuscenes_language output_root="$OUTPUT_ROOT"

export ON_POLICY_INIT_CKPT=/path/to/offline-language-run/checkpoints/last.ckpt
python -m simlingo_base_training.train_nuscenes_on_policy
```

The language cache stores top-64 teacher tokens plus residual vocabulary mass at
T=1. On-policy KL warms up over the first 10% of the full phase; prefix refreshes
do not restart it. This open-loop backend has no on-policy action stage. See the
[OmniDrive guide](omnidrive/README.md) for continuation and profiling options.

### Default loss weights

| Distillation coefficient | SimLingo | OmniDrive |
| --- | ---: | ---: |
| Ground-truth driving | 1.0 | 1.0 |
| Visual features | 0.5 | 1.0 |
| Driving queries / scene carriers | 0.5 | 1.0 |
| Teacher waypoints | 1.0 | 1.0 |
| Ego state | — | 1.0 |
| On-policy action correction | 0.2 | — |
| Language cross-entropy | **1.0** | **1.0** |
| Offline language KL | **0.8** | **0.1** |
| On-policy language KL | **1.0** | **0.1** |

Both language KL objectives use temperature 1.0. Training commands use Weights &
Biases by default; append `enable_wandb=false` to Hydra training commands to disable
it. For an offline W&B run, set `WANDB_MODE=offline`.

## Evaluation

### SimLingo: closed-loop CARLA / Bench2Drive

From `simlingo/`, with the simulator installed and a trained checkpoint:

```bash
export CARLA_ROOT=/path/to/CARLA_0.9.15
export SIMLINGO_STUDENT_CKPT=/path/to/driving-run/checkpoints/last.ckpt
export OUT_ROOT=/path/to/evaluation-results
bash eval.sh
```

The launcher evaluates all 220 bundled benchmark routes sequentially and writes
per-route JSON results, logs and visualization output under `OUT_ROOT`. Set
`ROUTE_PATH` to a directory of XML files for a subset. The evaluator starts and
stops its own CARLA server; use distinct `PORT` and `TM_PORT` values for concurrent
runs. Use `SIMLINGO_BASE_HYDRA_CONFIG` to select a saved model configuration.

Set `SIMLINGO_LANGUAGE_CKPT` to add commentary to student evaluation. Language
inference remains separate from driving. The `tools/` directory includes
inference benchmarks, run comparison and step-matched checkpoint selection.

### OmniDrive: open-loop nuScenes

From `omnidrive/`, retain the data variables set in Usage and evaluate a trained
driver with its saved configuration:

```bash
export NUSCENES_STAGE1_CKPT=/path/to/driving-run/checkpoints/last.ckpt
python -m simlingo_base_training.predict_nuscenes \
  --config /path/to/driving-run/.hydra/config.yaml \
  --checkpoint "$NUSCENES_STAGE1_CKPT" --output /path/to/predictions.json
python -m simlingo_base_training.eval_nuscenes \
  --predictions /path/to/predictions.json --data-root "$NUSCENES_ROOT" \
  --manifest "$NUSCENES_MANIFEST_DIR/val.jsonl" \
  --require-complete --output /path/to/metrics.json

python -m simlingo_base_training.eval_nuscenes_language \
  --config /path/to/language-run/.hydra/config.yaml \
  --checkpoint /path/to/language-run/checkpoints/last.ckpt \
  --output /path/to/commentary.jsonl
```

Planning evaluation includes 1/2/3-second displacement, collision and map-boundary
metrics. `--require-complete` rejects incomplete full-horizon prediction coverage.
The language evaluator writes commentary predictions and local text metrics.
For latency and parameter profiling, run
`python -m simlingo_base_training.benchmark_nuscenes_latency --help` in the
appropriate student or teacher environment.

### CPU regression checks

From either backend directory, with its environment active:

```bash
CUDA_VISIBLE_DEVICES='' python -m unittest discover -s tests -v
```

These tests cover correction losses and sampling, checkpoint loading, commentary
isolation, sparse KL, strict teacher targets, preset weights and on-policy
refresh/resume behavior. Full training, simulator scores and GPU latency require
the datasets, checkpoints and corresponding hardware.

## Citation

If you use DriveDistill, please cite the manuscript:

```bibtex
@unpublished{huang_drivedistill,
  title = {DriveDistill: A Unified Distillation Framework for Real-Time Autonomous Driving with Vision-Language-Action Models},
  author = {Huang, Xiangyu and Hua, Zhenlin and Shen, Qiaoan and Zhou, Han and Sural, Shounak and Rajkumar, Ragunathan},
  note = {Manuscript}
}
```

## License and acknowledgments

See [LICENSE](LICENSE). DriveDistill builds on
[SimLingo](https://github.com/RenzKa/simlingo),
[OmniDrive](https://github.com/NVlabs/OmniDrive), and
[Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive).
Bundled third-party components retain their own licenses and attribution:
[SimLingo notices](simlingo/THIRD_PARTY_NOTICES.md) and
[OmniDrive notices](omnidrive/THIRD_PARTY_NOTICES.md).
External datasets, pretrained backbones and teacher weights retain their original
licenses and access conditions.
