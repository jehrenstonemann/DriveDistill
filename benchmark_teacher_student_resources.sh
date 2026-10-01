#!/bin/bash
#SBATCH --job-name=model_resources
#SBATCH --account=bgpb-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --mem=96g
#SBATCH --time=02:00:00

set -euo pipefail

REPO_ROOT=${REPO_ROOT:-/u/zhua/DriveDistill}
RUNTIME_ROOT=${RUNTIME_ROOT:-/projects/bgpb/zhua/Depth-Alignment-AV/simlingo_omnidrive_runtime}
OMNIDRIVE_REPO=${OMNIDRIVE_REPO:-/projects/bgpb/zhua/Depth-Alignment-AV/OmniDrive}
SQFS_ROOT=${SQFS_ROOT:-/work/hdd/bgpb/nuscene_raw}
MANIFEST=${MANIFEST:-${RUNTIME_ROOT}/manifests_canbus/val.jsonl}
TEACHER_CHECKPOINT=${TEACHER_CHECKPOINT:-${RUNTIME_ROOT}/model_assets/omnidrive/iter_10548.pth}
STUDENT_RUN=${STUDENT_RUN:-${RUNTIME_ROOT}/training_outputs/outputs/language_2026_09_16_20_00_06_omnidrive_nuscenes_language}
STUDENT_CHECKPOINT=${STUDENT_CHECKPOINT:-${STUDENT_RUN}/checkpoints/last.ckpt}
STUDENT_CONFIG=${STUDENT_CONFIG:-${STUDENT_RUN}/.hydra/config.yaml}
STUDENT_PYTHON=${STUDENT_PYTHON:-/u/zhua/simlingo/venv/bin/python}
TEACHER_PYTHON=${TEACHER_PYTHON:-${RUNTIME_ROOT}/conda_env/omnidrive/bin/python}
OUTPUT_DIR=${OUTPUT_DIR:-${RUNTIME_ROOT}/resource_benchmark}
TEMP_ROOT=${SLURM_TMPDIR:-/tmp/model_resources_${SLURM_JOB_ID:-local}}
DATA_ROOT=${TEMP_ROOT}/nuscenes

if [[ -z "${TOKENIZER_PATH:-}" ]]; then
    vocab_size=$("$STUDENT_PYTHON" -c \
        'from omegaconf import OmegaConf; import sys; print(OmegaConf.load(sys.argv[1]).model.language_vocab_size)' \
        "$STUDENT_CONFIG")
    if [[ "$vocab_size" == 32000 ]]; then
        TOKENIZER_PATH=${RUNTIME_ROOT}/model_assets/pretrain_qformer
    else
        TOKENIZER_PATH=${RUNTIME_ROOT}/language_assets/student_action_tokenizer/student_action.model
    fi
fi

cd "$REPO_ROOT"
module load pytorch-conda/2.8
mkdir -p "$DATA_ROOT" "$OUTPUT_DIR"

selection_json=${TEMP_ROOT}/selection.json
extract_list=${TEMP_ROOT}/files.txt
"$STUDENT_PYTHON" - "$MANIFEST" "$selection_json" "$extract_list" <<'PY'
import json
import pathlib
import sys

records = [json.loads(line) for line in pathlib.Path(sys.argv[1]).open() if line.strip()]
lookup = {record["token"]: record for record in records}
for current in records:
    previous = lookup.get(current.get("prev"))
    previous2 = lookup.get(previous.get("prev")) if previous else None
    if previous2 is not None:
        chosen = [previous2, previous, current]
        break
else:
    raise RuntimeError("No val sample with two preceding frames")
paths = sorted({camera["filename"] for record in chosen for camera in record["cameras"].values()})
pathlib.Path(sys.argv[2]).write_text(json.dumps({"token": current["token"]}))
pathlib.Path(sys.argv[3]).write_text("".join(path + "\n" for path in paths))
PY
TOKEN=$("$STUDENT_PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["token"])' "$selection_json")

for index in $(seq 1 10); do
    unsquashfs -f -no-progress -d "$DATA_ROOT" -ef "$extract_list" "$SQFS_ROOT/p${index}.squashfs"
done

export HF_HOME=${RUNTIME_ROOT}/model_assets/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
export NUSCENES_LANGUAGE_TOKENIZER=$TOKENIZER_PATH

CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$REPO_ROOT" \
    "$STUDENT_PYTHON" -m simlingo_base_training.benchmark_nuscenes_latency \
    --mode student --checkpoint "$STUDENT_CHECKPOINT" --config "$STUDENT_CONFIG" \
    --data-root "$DATA_ROOT" --manifest "$MANIFEST" --token "$TOKEN" \
    --warmup 2 --repeats 10 --max-new-tokens 192 \
    --output "$OUTPUT_DIR/student.json"

CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$REPO_ROOT:$OMNIDRIVE_REPO" \
    "$TEACHER_PYTHON" -m simlingo_base_training.benchmark_nuscenes_latency \
    --mode teacher --checkpoint "$TEACHER_CHECKPOINT" \
    --omnidrive-repo "$OMNIDRIVE_REPO" --data-root "$DATA_ROOT" \
    --manifest "$MANIFEST" --token "$TOKEN" \
    --warmup 2 --repeats 10 --max-new-tokens 192 \
    --output "$OUTPUT_DIR/teacher.json"

echo "Student: $OUTPUT_DIR/student.json"
echo "Teacher: $OUTPUT_DIR/teacher.json"
