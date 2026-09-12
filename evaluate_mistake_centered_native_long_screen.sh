#!/bin/bash
set -euo pipefail

REPO_ROOT="/u/xhuang10/code/simlingo"
ROUTE_ROOT="${REPO_ROOT}/data/on_policy_routes/mistake_centered_screen"
RESULT_ROOT="${REPO_ROOT}/eval_results/mistake_centered_native_long_screen"
CHECKPOINT_ROOT="/projects/bgpb/xhuang10/simlingo_mistake_centered/run_2_native_long/checkpoints"
STUDENT_CONFIG="${REPO_ROOT}/simlingo_base_training/config/experiment/distill_custom_timm.yaml"
CONDA_PYTHON="/u/xhuang10/.conda/envs/simlingo/bin/python"

cd "${REPO_ROOT}"

run_screen() {
    local epoch="$1"
    local name="epoch_${epoch}"
    local output_path="${RESULT_ROOT}/${name}"

    if [[ -e "${output_path}" ]]; then
        echo "Refusing to overwrite existing screen path: ${output_path}" >&2
        exit 1
    fi

    echo "[$(date --iso-8601=seconds)] Starting ${name} screen."
    "${CONDA_PYTHON}" -u start_eval.py \
        --mode student \
        --out-root "${output_path}" \
        --route-path "${ROUTE_ROOT}" \
        --checkpoint "${CHECKPOINT_ROOT}/epoch=${epoch}.ckpt" \
        --partition gpuA100x4 \
        --account bgpb-delta-gpu \
        --slurm-time 02:00:00 \
        --slurm-mem 40gb \
        --max-parallel-jobs 8 \
        --tries 3 \
        --seeds 1 2 3 4 5 \
        --student-hydra-config "${STUDENT_CONFIG}"
}

run_screen 000
run_screen 008
run_screen 011

echo "[$(date --iso-8601=seconds)] Native long-run screen complete."