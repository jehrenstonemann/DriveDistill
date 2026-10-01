#!/bin/bash

set -euo pipefail

REPO_ROOT=${REPO_ROOT:-/u/zhua/DriveDistill}
RUNTIME_ROOT=${RUNTIME_ROOT:-/projects/bgpb/zhua/Depth-Alignment-AV/simlingo_omnidrive_runtime}
OUTPUT_ROOT=${OUTPUT_ROOT:-${RUNTIME_ROOT}/training_outputs}
RUN_NAME=${RUN_NAME:-language_$(date +%Y_%m_%d_%H_%M_%S)}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-omnidrive_nuscenes_language}
RUN_DIR=${OUTPUT_ROOT}/outputs/${RUN_NAME}_${EXPERIMENT_NAME}
LOG_DIR=${RUNTIME_ROOT}/slurm_logs

mkdir -p "$LOG_DIR"

train_submit=$(sbatch --parsable \
    --export=ALL,REPO_ROOT="$REPO_ROOT",RUNTIME_ROOT="$RUNTIME_ROOT",OUTPUT_ROOT="$OUTPUT_ROOT",TRAIN_RUN_NAME="$RUN_NAME" \
    --output="$LOG_DIR/language_train_${RUN_NAME}_%j.out" \
    "$REPO_ROOT/train_nuscenes_language.sh")
train_job=${train_submit%%;*}

# afterany avoids a permanently pending DependencyNeverSatisfied job.  The
# evaluation script itself requires last.ckpt and fails immediately if training
# ended before producing it.
eval_submit=$(sbatch --parsable \
    --dependency="afterany:${train_job}" \
    --export=ALL,REPO_ROOT="$REPO_ROOT",RUNTIME_ROOT="$RUNTIME_ROOT",RUN_DIR="$RUN_DIR" \
    --output="$LOG_DIR/language_eval_${RUN_NAME}_%j.out" \
    "$REPO_ROOT/eval_nuscenes_language.sh")
eval_job=${eval_submit%%;*}

printf 'Language training job: %s\n' "$train_job"
printf 'Language evaluation job: %s (starts when training exits; reads last.ckpt)\n' "$eval_job"
printf 'Run directory: %s\n' "$RUN_DIR"
printf 'Training log: %s/language_train_%s_%s.out\n' "$LOG_DIR" "$RUN_NAME" "$train_job"
printf 'Evaluation log: %s/language_eval_%s_%s.out\n' "$LOG_DIR" "$RUN_NAME" "$eval_job"
