#!/bin/bash
#SBATCH --job-name=teacher_lang_eval
#SBATCH --account=bgpb-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --mem=64g
#SBATCH --time=08:00:00

set -euo pipefail

REPO_ROOT=${REPO_ROOT:-/u/zhua/DriveDistill}
RUNTIME_ROOT=${RUNTIME_ROOT:-/projects/bgpb/zhua/Depth-Alignment-AV/simlingo_omnidrive_runtime}
OMNIDRIVE_REPO=${OMNIDRIVE_REPO:-/projects/bgpb/zhua/Depth-Alignment-AV/OmniDrive}
TEACHER_PYTHON=${TEACHER_PYTHON:-${RUNTIME_ROOT}/conda_env/omnidrive/bin/python}
CHECKPOINT=${CHECKPOINT:-${RUNTIME_ROOT}/model_assets/omnidrive/iter_10548.pth}
MANIFEST=${MANIFEST:-${RUNTIME_ROOT}/manifests_canbus/val.jsonl}
VQA_ZIP=${VQA_ZIP:-/projects/bgpb/zhua/Depth-Alignment-AV/omni_vqa/data_nusc.zip}
NUSCENES_SQFS_ROOT=${NUSCENES_SQFS_ROOT:-/work/hdd/bgpb/nuscene_raw}
NUSCENES_SQFS_COUNT=${NUSCENES_SQFS_COUNT:-10}
OUTPUT_DIR=${OUTPUT_DIR:-${RUNTIME_ROOT}/teacher_language_eval}
OUTPUT=${OUTPUT:-${OUTPUT_DIR}/language_eval_val.jsonl}
TEMP_ROOT=${SLURM_TMPDIR:-/tmp/omnidrive_language_eval_${SLURM_JOB_ID:-local}}
NUSCENES_ROOT=${TEMP_ROOT}/nuscenes
LANGUAGE_ROOT=${TEMP_ROOT}/omni_vqa

cd "$REPO_ROOT"
module load pytorch-conda/2.8
mkdir -p "$NUSCENES_ROOT" "$LANGUAGE_ROOT" "$OUTPUT_DIR"
unzip -q -o "$VQA_ZIP" 'data_nusc/desc/val/*' -d "$LANGUAGE_ROOT"

extract_args=()
max_args=()
if [[ "${SMOKE_TEST:-0}" == 1 ]]; then
    extract_list="$TEMP_ROOT/files.txt"
    "${STUDENT_PYTHON:-/u/zhua/simlingo/venv/bin/python}" - "$MANIFEST" "$extract_list" <<'PY'
import json, pathlib, sys
paths, count = set(), 0
for line in pathlib.Path(sys.argv[1]).open():
    record = json.loads(line)
    if all(record["future_mask"]):
        paths.update(camera["filename"] for camera in record["cameras"].values())
        count += 1
        if count == 2:
            break
pathlib.Path(sys.argv[2]).write_text("".join(path + "\n" for path in sorted(paths)))
PY
    extract_args=(-ef "$extract_list")
    max_args=(--max-samples 2)
fi
for index in $(seq 1 "$NUSCENES_SQFS_COUNT"); do
    unsquashfs -f -no-progress -d "$NUSCENES_ROOT" "${extract_args[@]}" \
        "$NUSCENES_SQFS_ROOT/p${index}.squashfs"
done

export PYTHONPATH=${REPO_ROOT}:${OMNIDRIVE_REPO}:${PYTHONPATH:-}
export HF_HOME=${RUNTIME_ROOT}/model_assets/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

env PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 \
    "$TEACHER_PYTHON" -m simlingo_base_training.eval_omnidrive_language \
    --omnidrive-repo "$OMNIDRIVE_REPO" --checkpoint "$CHECKPOINT" \
    --data-root "$NUSCENES_ROOT" --manifest "$MANIFEST" \
    --language-root "$LANGUAGE_ROOT" --output "$OUTPUT" \
    --device cuda:0 --max-new-tokens 192 "${max_args[@]}"
