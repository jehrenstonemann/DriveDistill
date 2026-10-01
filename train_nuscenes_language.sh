#!/bin/bash
#SBATCH --job-name=nusc_language
#SBATCH --account=bgpb-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --mem=64g
#SBATCH --time=24:00:00

set -euo pipefail

REPO_ROOT=${REPO_ROOT:-/u/zhua/DriveDistill}
RUNTIME_ROOT=${RUNTIME_ROOT:-/projects/bgpb/zhua/Depth-Alignment-AV/simlingo_omnidrive_runtime}
NUSCENES_SQFS_ROOT=${NUSCENES_SQFS_ROOT:-/work/hdd/bgpb/nuscene_raw}
MANIFEST_DIR=${MANIFEST_DIR:-${RUNTIME_ROOT}/manifests_canbus}
TEACHER_CACHE=${TEACHER_CACHE:-${RUNTIME_ROOT}/teacher_cache/trainval_canbus}
OUTPUT_ROOT=${OUTPUT_ROOT:-${RUNTIME_ROOT}/training_outputs}
VQA_ZIP=${VQA_ZIP:-/projects/bgpb/zhua/Depth-Alignment-AV/omni_vqa/data_nusc.zip}
TOKENIZER_PATH=${TOKENIZER_PATH:-${RUNTIME_ROOT}/model_assets/pretrain_qformer}
LANGUAGE_TEACHER_CACHE=${LANGUAGE_TEACHER_CACHE:-}
LANGUAGE_KL_WEIGHT=${LANGUAGE_KL_WEIGHT:-0.0}
LANGUAGE_CE_WEIGHT=${LANGUAGE_CE_WEIGHT:-1.0}
STUDENT_ENV=${STUDENT_ENV:-/u/zhua/simlingo/venv}
NUSCENES_ROOT=${SLURM_TMPDIR:-/tmp/simlingo_language_${SLURM_JOB_ID:-local}}/nuscenes
VQA_TMP_ROOT=${SLURM_TMPDIR:-/tmp/simlingo_language_${SLURM_JOB_ID:-local}}/omni_vqa
NUSCENES_SQFS_COUNT=${NUSCENES_SQFS_COUNT:-10}

cd "$REPO_ROOT"
module load pytorch-conda/2.8
set +u
conda activate "$STUDENT_ENV"
set -u

for required in "$VQA_ZIP" "$MANIFEST_DIR/train.jsonl" "$MANIFEST_DIR/val.jsonl" \
    "$TEACHER_CACHE/teacher_carrier_seeds.pt"; do
    [[ -e "$required" ]] || { echo "Missing required path: $required" >&2; exit 1; }
done

if [[ -z "${STAGE1_CKPT:-}" ]]; then
    STAGE1_CKPT=$(find "$OUTPUT_ROOT/outputs" -path '*/checkpoints/last.ckpt' \
        ! -path '*language*' -printf '%T@ %p\n' | sort -nr | head -1 | cut -d' ' -f2-)
fi
[[ -f "$STAGE1_CKPT" ]] || { echo "Missing Stage-1 checkpoint: $STAGE1_CKPT" >&2; exit 1; }

mkdir -p "$NUSCENES_ROOT" "$VQA_TMP_ROOT" "$OUTPUT_ROOT"
echo "Extracting language annotations to node-local storage: $VQA_TMP_ROOT"
unzip -q -o "$VQA_ZIP" 'data_nusc/desc/*' -d "$VQA_TMP_ROOT"

[[ -f "$TOKENIZER_PATH/tokenizer.model" ]] || {
    echo "Missing OmniDrive tokenizer: $TOKENIZER_PATH/tokenizer.model" >&2; exit 1;
}

echo "Extracting nuScenes sqfs files to node-local storage: $NUSCENES_ROOT"
extract_args=()
if [[ "${SMOKE_TEST:-0}" == 1 ]]; then
    extract_list="$NUSCENES_ROOT/smoke_extract_files.txt"
    "$STUDENT_ENV/bin/python" - "$MANIFEST_DIR" "$extract_list" <<'PY'
import json, pathlib, sys
paths = set()
for split in ("train", "val"):
    selected = 0
    for line in (pathlib.Path(sys.argv[1]) / f"{split}.jsonl").open():
        record = json.loads(line)
        if all(record["future_mask"]):
            paths.update(camera["filename"] for camera in record["cameras"].values())
            selected += 1
            if selected == 32:
                break
pathlib.Path(sys.argv[2]).write_text("".join(f"{path}\n" for path in sorted(paths)))
PY
    extract_args=(-ef "$extract_list")
fi
for index in $(seq 1 "$NUSCENES_SQFS_COUNT"); do
    sqfs="$NUSCENES_SQFS_ROOT/p${index}.squashfs"
    [[ -f "$sqfs" ]] || { echo "Missing sqfs: $sqfs" >&2; exit 1; }
    unsquashfs -f -no-progress -d "$NUSCENES_ROOT" "${extract_args[@]}" "$sqfs"
done

export PYTHONPATH=${REPO_ROOT}:${PYTHONPATH:-}
export HF_HOME=${RUNTIME_ROOT}/model_assets/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
export OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=5
export NUSCENES_ROOT NUSCENES_MANIFEST_DIR=$MANIFEST_DIR
export OMNIDRIVE_TEACHER_CACHE=$TEACHER_CACHE
export OMNIDRIVE_VQA_ROOT=$VQA_TMP_ROOT
export NUSCENES_LANGUAGE_TOKENIZER=$TOKENIZER_PATH
export NUSCENES_STAGE1_CKPT=$STAGE1_CKPT
export NUSCENES_LANGUAGE_TEACHER_CACHE=$LANGUAGE_TEACHER_CACHE

train_args=(experiment=nuscenes_language output_root="$OUTPUT_ROOT")
train_args+=(model.language_kl_weight="$LANGUAGE_KL_WEIGHT" model.language_ce_weight="$LANGUAGE_CE_WEIGHT")
if [[ "$LANGUAGE_KL_WEIGHT" != 0 && "$LANGUAGE_KL_WEIGHT" != 0.0 ]]; then
    [[ -d "$LANGUAGE_TEACHER_CACHE" ]] || {
        echo "LANGUAGE_TEACHER_CACHE is required when LANGUAGE_KL_WEIGHT is non-zero" >&2; exit 1;
    }
    train_args+=(data_module.language_teacher_cache_required=true)
fi
if [[ "${SMOKE_TEST:-0}" == 1 ]]; then
    train_args+=(max_epochs=1 data_module.batch_size=2 data_module.num_workers=0 data_module.max_samples=32 \
        limit_train_batches=1 limit_val_batches=1 enable_wandb=false \
        name=omnidrive_nuscenes_language_smoke)
fi
if [[ -n "${TRAIN_RUN_NAME:-}" ]]; then
    train_args+=(wandb_name="$TRAIN_RUN_NAME")
fi

echo "Stage-1 checkpoint: $STAGE1_CKPT"
torchrun --standalone --nproc_per_node=1 \
    "$REPO_ROOT/simlingo_base_training/train_nuscenes_language.py" "${train_args[@]}"
