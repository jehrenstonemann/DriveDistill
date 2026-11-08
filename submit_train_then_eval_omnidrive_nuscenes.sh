#!/bin/bash

set -euo pipefail
source "${REPO_ROOT:-/projects/bgpb/zhua/DriveDistill}/env_project.sh"

REPO_ROOT=${REPO_ROOT:-/projects/bgpb/zhua/DriveDistill}
RUNTIME_ROOT=${RUNTIME_ROOT:-/projects/bgpb/zhua/Depth-Alignment-AV/simlingo_omnidrive_runtime}
OUTPUT_ROOT=${OUTPUT_ROOT:-${RUNTIME_ROOT}/training_outputs}
# The alphabetic prefix forces Hydra/OmegaConf to keep this as a string instead
# of parsing an underscore-separated timestamp as an integer.
RUN_NAME=${RUN_NAME:-run_$(date +%Y_%m_%d_%H_%M_%S)}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-omnidrive_nuscenes_distill}
RUN_DIR=${OUTPUT_ROOT}/outputs/${RUN_NAME}_${EXPERIMENT_NAME}
LOG_DIR=${RUNTIME_ROOT}/slurm_logs
MANIFEST=${MANIFEST:-${RUNTIME_ROOT}/manifests_canbus/val.jsonl}
TEACHER_CACHE=${TEACHER_CACHE:-${RUNTIME_ROOT}/teacher_cache/trainval_canbus}

mkdir -p "$LOG_DIR"

train_submit=$(sbatch --parsable \
    --export=ALL,REPO_ROOT="$REPO_ROOT",RUNTIME_ROOT="$RUNTIME_ROOT",OUTPUT_ROOT="$OUTPUT_ROOT",TRAIN_RUN_NAME="$RUN_NAME" \
    --output="$LOG_DIR/train_${RUN_NAME}_%j.out" \
    "$REPO_ROOT/train_omnidrive_nuscenes.sh")
train_job=${train_submit%%;*}

eval_submit=$(sbatch --parsable \
    --dependency="afterany:${train_job}" \
    --export=ALL,REPO_ROOT="$REPO_ROOT",RUNTIME_ROOT="$RUNTIME_ROOT",RUN_DIR="$RUN_DIR",MANIFEST="$MANIFEST",TEACHER_CACHE="$TEACHER_CACHE" \
    --output="$LOG_DIR/eval_${RUN_NAME}_%j.out" \
    "$REPO_ROOT/eval_omnidrive_nuscenes.sh")
eval_job=${eval_submit%%;*}

printf 'Training job: %s\n' "$train_job"
printf 'Evaluation job: %s (starts after training exits and evaluates last.ckpt)\n' "$eval_job"
printf 'Run directory: %s\n' "$RUN_DIR"
printf 'Training log: %s/train_%s_%s.out\n' "$LOG_DIR" "$RUN_NAME" "$train_job"
printf 'Evaluation log: %s/eval_%s_%s.out\n' "$LOG_DIR" "$RUN_NAME" "$eval_job"
