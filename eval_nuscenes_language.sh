#!/bin/bash
#SBATCH --job-name=nusc_lang_eval
#SBATCH --account=bgpb-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --mem=64g
#SBATCH --time=12:00:00

set -euo pipefail
source "${REPO_ROOT:-/projects/bgpb/zhua/DriveDistill}/env_project.sh"

REPO_ROOT=${REPO_ROOT:-/projects/bgpb/zhua/DriveDistill}
RUNTIME_ROOT=${RUNTIME_ROOT:-/projects/bgpb/zhua/Depth-Alignment-AV/simlingo_omnidrive_runtime}
NUSCENES_SQFS_ROOT=${NUSCENES_SQFS_ROOT:-/work/hdd/bgpb/nuscene_raw}
MANIFEST_DIR=${MANIFEST_DIR:-${RUNTIME_ROOT}/manifests_canbus}
TEACHER_CACHE=${TEACHER_CACHE:-${RUNTIME_ROOT}/teacher_cache/trainval_canbus}
VQA_ZIP=${VQA_ZIP:-/projects/bgpb/zhua/Depth-Alignment-AV/omni_vqa/data_nusc.zip}
TOKENIZER_PATH=${TOKENIZER_PATH:-${RUNTIME_ROOT}/model_assets/pretrain_qformer}
STUDENT_ENV=${STUDENT_ENV:-/projects/bgpb/zhua/DriveDistill/.envs/student}
NUSCENES_SQFS_COUNT=${NUSCENES_SQFS_COUNT:-10}
SPLIT=${SPLIT:-val}
[[ -n "${RUN_DIR:-}" ]] || { echo "Set RUN_DIR to a language training output directory" >&2; exit 1; }
if [[ "${LANGUAGE_TRAIN_MODE:-}" == on_policy && ! -f "$RUN_DIR/completed.json" ]]; then
    echo "On-policy did not complete all rounds; refusing partial-run evaluation" >&2
    exit 1
fi
CHECKPOINT=${CHECKPOINT:-${RUN_DIR}/checkpoints/last.ckpt}
CONFIG=${CONFIG:-${RUN_DIR}/.hydra/config.yaml}
OUTPUT=${OUTPUT:-${RUN_DIR}/language_eval_${SPLIT}.jsonl}
NUSCENES_ROOT=${SLURM_TMPDIR:-/tmp/simlingo_language_eval_${SLURM_JOB_ID:-local}}/nuscenes
VQA_TMP_ROOT=${SLURM_TMPDIR:-/tmp/simlingo_language_eval_${SLURM_JOB_ID:-local}}/omni_vqa

cd "$REPO_ROOT"
module load pytorch-conda/2.8
set +u
conda activate "$STUDENT_ENV"
set -u
source "$REPO_ROOT/env_project.sh"
for required in "$VQA_ZIP" "$CHECKPOINT" "$CONFIG" "$TOKENIZER_PATH" "$MANIFEST_DIR/${SPLIT}.jsonl"; do
    [[ -e "$required" ]] || { echo "Missing required path: $required" >&2; exit 1; }
done
mkdir -p "$NUSCENES_ROOT" "$VQA_TMP_ROOT"
unzip -q -o "$VQA_ZIP" "data_nusc/desc/${SPLIT}/*" -d "$VQA_TMP_ROOT"

extract_args=()
max_args=()
if [[ "${SMOKE_TEST:-0}" == 1 ]]; then
    extract_list="$NUSCENES_ROOT/smoke_extract_files.txt"
    "$STUDENT_ENV/bin/python" - "$MANIFEST_DIR/${SPLIT}.jsonl" "$extract_list" <<'PY'
import json, pathlib, sys
paths, selected = set(), 0
for line in pathlib.Path(sys.argv[1]).open():
    record = json.loads(line)
    if all(record["future_mask"]):
        paths.update(camera["filename"] for camera in record["cameras"].values())
        selected += 1
        if selected == 2:
            break
pathlib.Path(sys.argv[2]).write_text("".join(f"{path}\n" for path in sorted(paths)))
PY
    extract_args=(-ef "$extract_list")
    max_args=(--max-samples 2)
fi
for index in $(seq 1 "$NUSCENES_SQFS_COUNT"); do
    unsquashfs -f -no-progress -d "$NUSCENES_ROOT" "${extract_args[@]}" \
        "$NUSCENES_SQFS_ROOT/p${index}.squashfs"
done

export PYTHONPATH=${REPO_ROOT}:${PYTHONPATH:-}
export HF_HOME=${RUNTIME_ROOT}/model_assets/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export NUSCENES_ROOT NUSCENES_MANIFEST_DIR=$MANIFEST_DIR
export OMNIDRIVE_TEACHER_CACHE=$TEACHER_CACHE OMNIDRIVE_VQA_ROOT=$VQA_TMP_ROOT
export NUSCENES_LANGUAGE_TOKENIZER=$TOKENIZER_PATH NUSCENES_STAGE1_CKPT=$CHECKPOINT

"$STUDENT_ENV/bin/python" -m simlingo_base_training.eval_nuscenes_language \
    --config "$CONFIG" --checkpoint "$CHECKPOINT" --output "$OUTPUT" \
    --device cuda:0 --split "$SPLIT" "${max_args[@]}"
