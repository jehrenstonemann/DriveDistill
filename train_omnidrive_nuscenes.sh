#!/bin/bash
#SBATCH --job-name=omnidrive_nusc
#SBATCH --account=bgpb-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --mem=64g
#SBATCH --time=24:00:00

set -euo pipefail
source "${REPO_ROOT:-/projects/bgpb/zhua/DriveDistill}/env_project.sh"

REPO_ROOT=${REPO_ROOT:-/projects/bgpb/zhua/DriveDistill}
RUNTIME_ROOT=${RUNTIME_ROOT:-/projects/bgpb/zhua/Depth-Alignment-AV/simlingo_omnidrive_runtime}
OMNIDRIVE_REPO=${OMNIDRIVE_REPO:-/projects/bgpb/zhua/Depth-Alignment-AV/OmniDrive}
NUSCENES_SQFS_ROOT=${NUSCENES_SQFS_ROOT:-/work/hdd/bgpb/nuscene_raw}
NUSCENES_META_ROOT=${NUSCENES_META_ROOT:-/projects/bgpb/zhua/Depth-Alignment-AV/nus_train_meta}
CAN_BUS_ZIP=${CAN_BUS_ZIP:-${RUNTIME_ROOT}/downloads/can_bus.zip}

TEACHER_PYTHON=${TEACHER_PYTHON:-${RUNTIME_ROOT}/conda_env/omnidrive/bin/python}
STUDENT_ENV=${STUDENT_ENV:-/projects/bgpb/zhua/DriveDistill/.envs/student}
MANIFEST_DIR=${MANIFEST_DIR:-${RUNTIME_ROOT}/manifests_canbus}
TEACHER_CACHE=${TEACHER_CACHE:-${RUNTIME_ROOT}/teacher_cache/trainval_canbus}
OMNIDRIVE_CHECKPOINT=${OMNIDRIVE_CHECKPOINT:-${RUNTIME_ROOT}/model_assets/omnidrive/iter_10548.pth}
OUTPUT_ROOT=${OUTPUT_ROOT:-${RUNTIME_ROOT}/training_outputs}
HF_HOME=${HF_HOME:-${RUNTIME_ROOT}/model_assets/huggingface}
NUSCENES_ROOT=${SLURM_TMPDIR:-/tmp/simlingo_nuscenes_${SLURM_JOB_ID:-local}}
NUSCENES_SQFS_COUNT=${NUSCENES_SQFS_COUNT:-10}

# Teacher caching is a separate offline stage; student training parameters live
# only in config/experiment/distill_omnidrive_nuscenes.yaml.
TEACHER_BATCH_SIZE=${TEACHER_BATCH_SIZE:-16}

cd "$REPO_ROOT"
module load pytorch-conda/2.8
# Delta's conda activation hooks reference optional backup variables.
set +u
conda activate "$STUDENT_ENV"
set -u
source "$REPO_ROOT/env_project.sh"

echo "START TIME: $(date)"
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    scontrol show job "$SLURM_JOB_ID"
fi
nproc
nvidia-smi
echo "teacher_batch_size=$TEACHER_BATCH_SIZE"

export PYTHONPATH=${REPO_ROOT}:${PYTHONPATH:-}
export MASTER_ADDR=localhost
export NCCL_DEBUG=INFO
export OMP_NUM_THREADS=5
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=5
export WANDB__SERVICE_WAIT=300
export WANDB_MODE=offline
export HF_HOME
export HF_HUB_CACHE=${HF_HOME}/hub
export TRANSFORMERS_CACHE=${HF_HOME}/transformers
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

for required in \
    "$TEACHER_PYTHON" \
    "$STUDENT_ENV/bin/python" \
    "$OMNIDRIVE_CHECKPOINT" \
    "$CAN_BUS_ZIP" \
    "$NUSCENES_META_ROOT/v1.0-trainval" \
    "$NUSCENES_META_ROOT/maps" \
    "$HF_HUB_CACHE/models--timm--eva02_base_patch14_448.mim_in22k_ft_in22k_in1k"; do
    [[ -e "$required" ]] || { echo "Missing required path: $required" >&2; exit 1; }
done

mkdir -p "$NUSCENES_ROOT" "$MANIFEST_DIR" "$TEACHER_CACHE" "$OUTPUT_ROOT"
ln -sfn "$NUSCENES_META_ROOT/v1.0-trainval" "$NUSCENES_ROOT/v1.0-trainval"
ln -sfn "$NUSCENES_META_ROOT/maps" "$NUSCENES_ROOT/maps"
echo "Extracting CAN-bus expansion only to temporary storage: $NUSCENES_ROOT"
unzip -q -o "$CAN_BUS_ZIP" -d "$NUSCENES_ROOT"

if [[ "${REBUILD_MANIFEST:-0}" == 1 ]] || \
   [[ ! -s "$MANIFEST_DIR/train.jsonl" ]] || [[ ! -s "$MANIFEST_DIR/val.jsonl" ]]; then
    echo "Generating manifests with real CAN-bus state"
    "$STUDENT_ENV/bin/python" -m simlingo_base_training.nuscenes.manifest \
        --data-root "$NUSCENES_ROOT" \
        --output-dir "$MANIFEST_DIR" \
        --splits train val
fi

echo "Extracting nuScenes sqfs files only to temporary storage: $NUSCENES_ROOT"
extract_args=()
if [[ "${SMOKE_TEST:-0}" == 1 ]]; then
    extract_list="$NUSCENES_ROOT/smoke_extract_files.txt"
    "$STUDENT_ENV/bin/python" - "$MANIFEST_DIR" "$extract_list" <<'PY'
import json
import pathlib
import sys

manifest_root = pathlib.Path(sys.argv[1])
paths = set()
for split in ("train", "val"):
    for line in (manifest_root / f"{split}.jsonl").open():
        if line.strip():
            record = json.loads(line)
            paths.update(camera["filename"] for camera in record["cameras"].values())
pathlib.Path(sys.argv[2]).write_text("".join(f"{path}\n" for path in sorted(paths)))
PY
    extract_args=(-ef "$extract_list")
fi
for index in $(seq 1 "$NUSCENES_SQFS_COUNT"); do
    sqfs="$NUSCENES_SQFS_ROOT/p${index}.squashfs"
    [[ -f "$sqfs" ]] || { echo "Missing sqfs: $sqfs" >&2; exit 1; }
    unsquashfs -f -no-progress -d "$NUSCENES_ROOT" "${extract_args[@]}" "$sqfs"
done

cache_is_complete() {
    "$STUDENT_ENV/bin/python" - "$MANIFEST_DIR" "$TEACHER_CACHE" <<'PY'
import json
import pathlib
import sys

manifest_root = pathlib.Path(sys.argv[1])
cache_root = pathlib.Path(sys.argv[2])
for split in ("train", "val"):
    expected = sum(
        all(json.loads(line)["future_mask"])
        for line in (manifest_root / f"{split}.jsonl").open()
        if line.strip()
    )
    metadata_path = cache_root / f"metadata_{split}.json"
    if not metadata_path.is_file():
        raise SystemExit(1)
    metadata = json.loads(metadata_path.read_text())
    if metadata.get("schema_version") != 5:
        raise SystemExit(1)
    if metadata.get("samples_seen") != expected:
        raise SystemExit(1)
    if metadata.get("valid_teacher_plans") != 0:
        raise SystemExit(1)
    if metadata.get("invalid_teacher_plans") != expected:
        raise SystemExit(1)
PY
}

if [[ "${REBUILD_TEACHER_CACHE:-0}" == 1 ]] || ! cache_is_complete; then
    echo "Stage 1/2: generating missing schema-v5 teacher cache with batch size $TEACHER_BATCH_SIZE"
    for split in train val; do
        env PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 \
            "$TEACHER_PYTHON" -m simlingo_base_training.cache_omnidrive_teacher \
            --omnidrive-repo "$OMNIDRIVE_REPO" \
            --checkpoint "$OMNIDRIVE_CHECKPOINT" \
            --data-root "$NUSCENES_ROOT" \
            --manifest-dir "$MANIFEST_DIR" \
            --split "$split" \
            --output-dir "$TEACHER_CACHE" \
            --batch-size "$TEACHER_BATCH_SIZE" \
            --no-generate-planning
    done
else
    echo "Stage 1/2: complete teacher cache found; skipping cache generation"
fi

echo "Stage 2/2: training SimLingo from the Hydra experiment configuration"
export NUSCENES_ROOT
export NUSCENES_MANIFEST_DIR=$MANIFEST_DIR
export OMNIDRIVE_TEACHER_CACHE=$TEACHER_CACHE

train_args=(
    experiment=distill_omnidrive_nuscenes
    output_root="$OUTPUT_ROOT"
)
if [[ "${SMOKE_TEST:-0}" == 1 ]]; then
    train_args+=(
        max_epochs=1
        data_module.batch_size=2
        data_module.num_workers=0
        limit_train_batches=1
        limit_val_batches=1
        enable_wandb=false
        name=omnidrive_nuscenes_smoke
    )
fi
if [[ -n "${RESUME_PATH:-}" ]]; then
    train_args+=(resume=true resume_path="$RESUME_PATH")
fi
if [[ -n "${TRAIN_RUN_NAME:-}" ]]; then
    train_args+=(wandb_name="$TRAIN_RUN_NAME")
fi

"$STUDENT_ENV/bin/python" -m torch.distributed.run --standalone --nproc_per_node=1 \
    "$REPO_ROOT/simlingo_base_training/train_omnidrive_nuscenes.py" \
    "${train_args[@]}"

echo "END TIME: $(date)"
