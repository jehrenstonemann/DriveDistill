#!/bin/bash
#SBATCH --job-name=omni_lang_logits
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
TEACHER_PYTHON=${TEACHER_PYTHON:-${RUNTIME_ROOT}/conda_env/omnidrive/bin/python}
CHECKPOINT=${CHECKPOINT:-${RUNTIME_ROOT}/model_assets/omnidrive/iter_10548.pth}
TOKENIZER=${TOKENIZER:-${RUNTIME_ROOT}/model_assets/pretrain_qformer}
MANIFEST_DIR=${MANIFEST_DIR:-${RUNTIME_ROOT}/manifests_canbus}
VQA_ZIP=${VQA_ZIP:-/projects/bgpb/zhua/Depth-Alignment-AV/omni_vqa/data_nusc.zip}
SQFS_ROOT=${SQFS_ROOT:-/work/hdd/bgpb/nuscene_raw}
SPLIT=${SPLIT:-train}
RESPONSES=${RESPONSES:-}
MODE=$([[ -n "$RESPONSES" ]] && echo on_policy || echo teacher_forcing)
OUTPUT_DIR=${OUTPUT_DIR:-${RUNTIME_ROOT}/language_teacher_cache/${MODE}}
TEMP_ROOT=${SLURM_TMPDIR:-/tmp/omnidrive_language_logits_${SLURM_JOB_ID:-local}}
DATA_ROOT=${TEMP_ROOT}/nuscenes
LANGUAGE_ROOT=${TEMP_ROOT}/omni_vqa

cd "$REPO_ROOT"
module load pytorch-conda/2.8
mkdir -p "$DATA_ROOT" "$LANGUAGE_ROOT" "$OUTPUT_DIR"
unzip -q -o "$VQA_ZIP" "data_nusc/desc/${SPLIT}/*" -d "$LANGUAGE_ROOT"
extract_args=()
if [[ -n "${MAX_SAMPLES:-}" ]]; then
    extract_list=${TEMP_ROOT}/files.txt
    "${STUDENT_PYTHON:-/projects/bgpb/zhua/DriveDistill/.envs/student/bin/python}" - "$MANIFEST_DIR/${SPLIT}.jsonl" "$extract_list" "$MAX_SAMPLES" <<'PY'
import json, pathlib, sys
paths, selected = set(), 0
for line in pathlib.Path(sys.argv[1]).open():
    record = json.loads(line)
    if not all(record["future_mask"]):
        continue
    paths.update(camera["filename"] for camera in record["cameras"].values())
    selected += 1
    if selected >= int(sys.argv[3]):
        break
pathlib.Path(sys.argv[2]).write_text("".join(path + "\n" for path in sorted(paths)))
PY
    extract_args=(-ef "$extract_list")
fi
for index in $(seq 1 10); do
    unsquashfs -f -no-progress -d "$DATA_ROOT" "${extract_args[@]}" "$SQFS_ROOT/p${index}.squashfs"
done

export PYTHONPATH=${REPO_ROOT}:${OMNIDRIVE_REPO}:${PYTHONPATH:-}
export HF_HOME=${RUNTIME_ROOT}/model_assets/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
args=(
    --omnidrive-repo "$OMNIDRIVE_REPO" --checkpoint "$CHECKPOINT"
    --data-root "$DATA_ROOT" --manifest "$MANIFEST_DIR/${SPLIT}.jsonl"
    --language-root "$LANGUAGE_ROOT" --tokenizer "$TOKENIZER"
    --output-dir "$OUTPUT_DIR" --device cuda:0 --topk "${TOPK:-64}"
)
[[ -z "$RESPONSES" ]] || args+=(--responses "$RESPONSES")
[[ -z "${MAX_SAMPLES:-}" ]] || args+=(--max-samples "$MAX_SAMPLES")
[[ "${OVERWRITE:-0}" != 1 ]] || args+=(--overwrite)
"$TEACHER_PYTHON" -m simlingo_base_training.cache_omnidrive_language_logits "${args[@]}"
