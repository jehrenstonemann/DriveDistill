#!/bin/bash

set -euo pipefail
source "${REPO_ROOT:-/projects/bgpb/zhua/DriveDistill}/env_project.sh"

REPO_ROOT=${REPO_ROOT:-/projects/bgpb/zhua/DriveDistill}
RUNTIME_ROOT=${RUNTIME_ROOT:-/projects/bgpb/zhua/Depth-Alignment-AV/simlingo_omnidrive_runtime}
OUTPUT_ROOT=${OUTPUT_ROOT:-${RUNTIME_ROOT}/training_outputs}
RUN_NAME=${RUN_NAME:-language_$(date +%Y_%m_%d_%H_%M_%S)}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-omnidrive_nuscenes_language}
RUN_DIR=${OUTPUT_ROOT}/outputs/${RUN_NAME}_${EXPERIMENT_NAME}
LOG_DIR=${RUNTIME_ROOT}/slurm_logs
LANGUAGE_TRAIN_MODE=${LANGUAGE_TRAIN_MODE:-on_policy}
LANGUAGE_KL_WEIGHT=${LANGUAGE_KL_WEIGHT:-0.1}
[[ "$EXPERIMENT_NAME" == omnidrive_nuscenes_language ]] || { echo "Unsupported EXPERIMENT_NAME" >&2; exit 1; }
[[ ! -e "$RUN_DIR" ]] || { echo "Run already exists: $RUN_DIR; choose a new RUN_NAME" >&2; exit 1; }
# Resolve initialization once on the login node, not again after queueing.
if [[ -z "${STAGE1_CKPT:-}" ]]; then
    STAGE1_CKPT=$(find "$OUTPUT_ROOT/outputs" -path '*/checkpoints/last.ckpt' \
        ! -path '*language*' -printf '%T@ %p\n' | sort -nr | head -1 | cut -d' ' -f2-)
fi
[[ -f "$STAGE1_CKPT" ]] || { echo "Missing Stage-1 checkpoint" >&2; exit 1; }
time_args=(--time=24:00:00)
if [[ "$LANGUAGE_TRAIN_MODE" == teacher_forcing ]]; then
    export LANGUAGE_AUTO_REQUEUE=1
    time_args+=(--requeue)
fi
if [[ "$LANGUAGE_TRAIN_MODE" == on_policy ]]; then
    if [[ -z "${ON_POLICY_INIT_CKPT:-}" ]]; then
        ON_POLICY_INIT_CKPT=$(find "$OUTPUT_ROOT/outputs" -path '*language/checkpoints/last.ckpt' \
            ! -path '*smoke*' -printf '%T@ %p\n' | sort -nr | head -1 | cut -d' ' -f2-)
    fi
    [[ -f "$ON_POLICY_INIT_CKPT" ]] || { echo "Missing on-policy initialization checkpoint" >&2; exit 1; }
    export ON_POLICY_INIT_CKPT
    # Same job ID is requeued at the 22-hour budget. Eval keeps waiting for its
    # final termination; no extra train/eval jobs are submitted on continuation.
    export ON_POLICY_AUTO_REQUEUE=1
    export ON_POLICY_TIME_BUDGET_SECONDS=79200
    time_args=(--time=24:00:00 --requeue)
fi
export LANGUAGE_TRAIN_MODE LANGUAGE_KL_WEIGHT STAGE1_CKPT

PREFLIGHT_ONLY=1 bash "$REPO_ROOT/train_nuscenes_language.sh"
mkdir -p "$LOG_DIR"

train_submit=$(sbatch --parsable \
    "${time_args[@]}" \
    --export=ALL,REPO_ROOT="$REPO_ROOT",RUNTIME_ROOT="$RUNTIME_ROOT",OUTPUT_ROOT="$OUTPUT_ROOT",TRAIN_RUN_NAME="$RUN_NAME" \
    --output="$LOG_DIR/language_train_${RUN_NAME}_%j.out" \
    "$REPO_ROOT/train_nuscenes_language.sh")
train_job=${train_submit%%;*}

# afterany avoids a permanently pending DependencyNeverSatisfied job.  The
# evaluation script itself requires last.ckpt and fails immediately if training
# ended before producing it.
eval_submit=$(sbatch --parsable \
    --dependency="afterany:${train_job}" \
    --export=ALL,REPO_ROOT="$REPO_ROOT",RUNTIME_ROOT="$RUNTIME_ROOT",RUN_DIR="$RUN_DIR",CHECKPOINT="$RUN_DIR/checkpoints/last.ckpt",CONFIG="$RUN_DIR/.hydra/config.yaml",OUTPUT="$RUN_DIR/language_eval_val.jsonl",SPLIT=val \
    --output="$LOG_DIR/language_eval_${RUN_NAME}_%j.out" \
    "$REPO_ROOT/eval_nuscenes_language.sh")
eval_job=${eval_submit%%;*}

printf 'Language training job: %s\n' "$train_job"
printf 'Language evaluation job: %s (starts when training exits; reads last.ckpt)\n' "$eval_job"
printf 'Run directory: %s\n' "$RUN_DIR"
printf 'Training log: %s/language_train_%s_%s.out\n' "$LOG_DIR" "$RUN_NAME" "$train_job"
printf 'Evaluation log: %s/language_eval_%s_%s.out\n' "$LOG_DIR" "$RUN_NAME" "$eval_job"
