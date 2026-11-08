#!/bin/bash
#SBATCH --job-name=omnidrive_eval
#SBATCH --account=bgpb-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --mem=64g
#SBATCH --time=06:00:00

set -euo pipefail
source "${REPO_ROOT:-/projects/bgpb/zhua/DriveDistill}/env_project.sh"

REPO_ROOT=${REPO_ROOT:-/projects/bgpb/zhua/DriveDistill}
RUNTIME_ROOT=${RUNTIME_ROOT:-/projects/bgpb/zhua/Depth-Alignment-AV/simlingo_omnidrive_runtime}
NUSCENES_SQFS_ROOT=${NUSCENES_SQFS_ROOT:-/work/hdd/bgpb/nuscene_raw}
NUSCENES_META_ROOT=${NUSCENES_META_ROOT:-/projects/bgpb/zhua/Depth-Alignment-AV/nus_train_meta}
RUN_DIR=${RUN_DIR:-${RUNTIME_ROOT}/training_outputs/outputs/2026_09_04_23_00_50_omnidrive_nuscenes_distill}
CHECKPOINT=${CHECKPOINT:-${RUN_DIR}/checkpoints/last.ckpt}
MANIFEST=${MANIFEST:-${RUNTIME_ROOT}/manifests_canbus/val.jsonl}
TEACHER_CACHE=${TEACHER_CACHE:-${RUNTIME_ROOT}/teacher_cache/trainval_canbus}
NUSCENES_ROOT=${SLURM_TMPDIR:-/tmp/simlingo_nuscenes_eval_${SLURM_JOB_ID:-local}}
NUSCENES_SQFS_COUNT=${NUSCENES_SQFS_COUNT:-10}
PREDICTIONS=${PREDICTIONS:-${RUN_DIR}/predictions_val.json}
METRICS=${METRICS:-${RUN_DIR}/metrics_val.json}
STUDENT_ENV=${STUDENT_ENV:-/projects/bgpb/zhua/DriveDistill/.envs/student}
HF_HOME=${HF_HOME:-${RUNTIME_ROOT}/model_assets/huggingface}

cd "$REPO_ROOT"
module load pytorch-conda/2.8
set +u
conda activate "$STUDENT_ENV"
set -u
source "$REPO_ROOT/env_project.sh"

echo "START TIME: $(date)"
nvidia-smi

export PYTHONPATH=${REPO_ROOT}:${PYTHONPATH:-}
export HF_HOME
export HF_HUB_CACHE=${HF_HOME}/hub
export TRANSFORMERS_CACHE=${HF_HOME}/transformers
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=5
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=5

for required in \
    "$CHECKPOINT" \
    "$RUN_DIR/.hydra/config.yaml" \
    "$MANIFEST" \
    "$NUSCENES_META_ROOT/v1.0-trainval" \
    "$NUSCENES_META_ROOT/maps" \
    "$HF_HUB_CACHE/models--timm--eva02_base_patch14_448.mim_in22k_ft_in22k_in1k"; do
    [[ -e "$required" ]] || { echo "Missing required path: $required" >&2; exit 1; }
done

mkdir -p "$NUSCENES_ROOT" "$(dirname "$PREDICTIONS")" "$(dirname "$METRICS")"
ln -sfn "$NUSCENES_META_ROOT/v1.0-trainval" "$NUSCENES_ROOT/v1.0-trainval"
ln -sfn "$NUSCENES_META_ROOT/maps" "$NUSCENES_ROOT/maps"

echo "Extracting p1-p10 sqfs only to temporary storage: $NUSCENES_ROOT"
extract_args=()
if [[ "${SMOKE_TEST:-0}" == 1 ]]; then
    extract_list="$NUSCENES_ROOT/smoke_extract_files.txt"
    "$STUDENT_ENV/bin/python" - "$MANIFEST" "$extract_list" <<'PY'
import json
import pathlib
import sys

paths = set()
for line in pathlib.Path(sys.argv[1]).open():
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

export NUSCENES_ROOT
export NUSCENES_MANIFEST_DIR=$(dirname "$MANIFEST")
export OMNIDRIVE_TEACHER_CACHE=$TEACHER_CACHE
echo "Generating val predictions from: $CHECKPOINT"
"$STUDENT_ENV/bin/python" -m simlingo_base_training.predict_nuscenes \
    --config "$RUN_DIR/.hydra/config.yaml" \
    --checkpoint "$CHECKPOINT" \
    --split val \
    --device cuda:0 \
    --output "$PREDICTIONS"

echo "Computing nuScenes planning metrics"
"$STUDENT_ENV/bin/python" -m simlingo_base_training.eval_nuscenes \
    --predictions "$PREDICTIONS" \
    --data-root "$NUSCENES_ROOT" \
    --manifest "$MANIFEST" \
    --require-complete \
    --output "$METRICS"

echo "Predictions: $PREDICTIONS"
echo "Metrics: $METRICS"
echo "END TIME: $(date)"
