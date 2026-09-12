#!/bin/bash
#SBATCH --job-name=score_full_part1_opd_220
#SBATCH --account=bgpb-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --output=/projects/bgpb/xhuang10/simlingo_mistake_centered/offline_anchor_comparison/logs/full_part1_220_%j.out
#SBATCH --error=/projects/bgpb/xhuang10/simlingo_mistake_centered/offline_anchor_comparison/logs/full_part1_220_%j.err

set -euo pipefail

REPO_ROOT="/u/xhuang10/code/simlingo"
PYTHON="/u/xhuang10/.conda/envs/simlingo/bin/python"
ROUTE_ROOT="${REPO_ROOT}/leaderboard/data/bench2drive_split"
STUDENT_CONFIG="${REPO_ROOT}/simlingo_base_training/config/experiment/distill_custom_timm.yaml"
RUN_BASE="/projects/bgpb/xhuang10/simlingo_mistake_centered/offline_anchor_comparison"
FULL_CHECKPOINT="${RUN_BASE}/full_part1_correction/checkpoints/epoch=000.ckpt"
RESULT_BASE="${REPO_ROOT}/eval_results/Bench2Drive"
CONTROL_RESULT="${RESULT_BASE}/on_policy_epoch000_220_seed42"
FULL_RESULT="${RESULT_BASE}/full_part1_on_policy_epoch000_220_seed42"
SUMMARY_PATH="${RESULT_BASE}/control_loss_vs_full_part1_on_policy_220_seed42.json"
SEED=42

for path in \
    "${PYTHON}" \
    "${ROUTE_ROOT}" \
    "${STUDENT_CONFIG}" \
    "${FULL_CHECKPOINT}" \
    "${CONTROL_RESULT}"; do
    if [[ ! -r "${path}" ]]; then
        echo "Required input is not readable: ${path}" >&2
        exit 1
    fi
done

route_count=$(find "${ROUTE_ROOT}" -maxdepth 1 -type f -name '*.xml' | wc -l)
if [[ "${route_count}" -ne 220 ]]; then
    echo "Expected 220 route XMLs, found ${route_count}." >&2
    exit 1
fi
if [[ -e "${FULL_RESULT}" ]]; then
    echo "Refusing to mix results with existing path: ${FULL_RESULT}" >&2
    exit 1
fi

cd "${REPO_ROOT}"

"${PYTHON}" -u start_eval.py \
    --mode student \
    --out-root "${FULL_RESULT}" \
    --route-path "${ROUTE_ROOT}" \
    --checkpoint "${FULL_CHECKPOINT}" \
    --partition gpuA100x4 \
    --account bgpb-delta-gpu \
    --slurm-time 02:00:00 \
    --slurm-mem 40gb \
    --max-parallel-jobs 9 \
    --tries 3 \
    --seeds "${SEED}" \
    --world-port-start 20000 \
    --traffic-manager-port-start 40000 \
    --student-hydra-config "${STUDENT_CONFIG}"

"${PYTHON}" tools/compare_bench2drive_runs.py \
    --routes "${ROUTE_ROOT}" \
    --baseline-res "${CONTROL_RESULT}/simlingo_student/bench2drive/${SEED}/res" \
    --candidate-res "${FULL_RESULT}/simlingo_student/bench2drive/${SEED}/res" \
    --output "${SUMMARY_PATH}"

echo "Full-part1 on-policy score and paired comparison written to ${SUMMARY_PATH}."
