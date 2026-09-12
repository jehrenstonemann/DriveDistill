#!/bin/bash
set -euo pipefail

REPO_ROOT="/u/xhuang10/code/simlingo"
PYTHON="/u/xhuang10/.conda/envs/simlingo/bin/python"
ROUTE_ROOT="${REPO_ROOT}/leaderboard/data/bench2drive_split"
STUDENT_CONFIG="${REPO_ROOT}/simlingo_base_training/config/experiment/distill_custom_timm.yaml"
RT_VLA_CHECKPOINT="/projects/bgpb/checkpoints/epoch=015.ckpt"
ON_POLICY_CHECKPOINT="/projects/bgpb/xhuang10/simlingo_mistake_centered/run_2_native_long/checkpoints/epoch=000.ckpt"
RESULT_ROOT="${REPO_ROOT}/eval_results/Bench2Drive"
RT_VLA_ROOT="${RESULT_ROOT}/rt_vla_220_seed42"
ON_POLICY_ROOT="${RESULT_ROOT}/on_policy_epoch000_220_seed42"
SUMMARY_PATH="${RESULT_ROOT}/rt_vla_vs_on_policy_220_seed42.json"
SEED=42

for path in "${PYTHON}" "${ROUTE_ROOT}" "${STUDENT_CONFIG}" "${RT_VLA_CHECKPOINT}" "${ON_POLICY_CHECKPOINT}"; do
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

for output_root in "${RT_VLA_ROOT}" "${ON_POLICY_ROOT}"; do
    if [[ -e "${output_root}" ]]; then
        echo "Refusing to mix results with existing path: ${output_root}" >&2
        exit 1
    fi
done

cd "${REPO_ROOT}"

"${PYTHON}" -u start_eval.py \
    --mode student \
    --out-root "${RT_VLA_ROOT}" \
    --route-path "${ROUTE_ROOT}" \
    --checkpoint "${RT_VLA_CHECKPOINT}" \
    --partition gpuA100x4 \
    --account bgpb-delta-gpu \
    --slurm-time 02:00:00 \
    --slurm-mem 40gb \
    --max-parallel-jobs 9 \
    --tries 3 \
    --seeds "${SEED}" \
    --world-port-start 10000 \
    --traffic-manager-port-start 30000 \
    --student-hydra-config "${STUDENT_CONFIG}" &
rt_vla_pid=$!

"${PYTHON}" -u start_eval.py \
    --mode student \
    --out-root "${ON_POLICY_ROOT}" \
    --route-path "${ROUTE_ROOT}" \
    --checkpoint "${ON_POLICY_CHECKPOINT}" \
    --partition gpuA100x4 \
    --account bgpb-delta-gpu \
    --slurm-time 02:00:00 \
    --slurm-mem 40gb \
    --max-parallel-jobs 9 \
    --tries 3 \
    --seeds "${SEED}" \
    --world-port-start 20000 \
    --traffic-manager-port-start 40000 \
    --student-hydra-config "${STUDENT_CONFIG}" &
on_policy_pid=$!

status=0
wait "${rt_vla_pid}" || status=1
wait "${on_policy_pid}" || status=1
if [[ "${status}" -ne 0 ]]; then
    echo "At least one evaluation manager failed." >&2
    exit "${status}"
fi

"${PYTHON}" tools/compare_bench2drive_runs.py \
    --routes "${ROUTE_ROOT}" \
    --baseline-res "${RT_VLA_ROOT}/simlingo_student/bench2drive/${SEED}/res" \
    --candidate-res "${ON_POLICY_ROOT}/simlingo_student/bench2drive/${SEED}/res" \
    --output "${SUMMARY_PATH}"