#!/bin/bash
#SBATCH --job-name=opd_step_match_220
#SBATCH --account=bgpb-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --output=/projects/bgpb/xhuang10/simlingo_mistake_centered/offline_anchor_comparison/logs/step_match_220_%j.out
#SBATCH --error=/projects/bgpb/xhuang10/simlingo_mistake_centered/offline_anchor_comparison/logs/step_match_220_%j.err

set -euo pipefail

REPO_ROOT="/u/xhuang10/code/simlingo"
PYTHON="/u/xhuang10/.conda/envs/simlingo/bin/python"
ROUTES="${REPO_ROOT}/leaderboard/data/bench2drive_split"
CONFIG="${REPO_ROOT}/simlingo_base_training/config/experiment/distill_custom_timm.yaml"
RESULT_BASE="${REPO_ROOT}/eval_results/Bench2Drive"
BASELINE="${RESULT_BASE}/on_policy_epoch000_220_seed42/simlingo_student/bench2drive/42/res"
CANDIDATE="${RESULT_BASE}/step_matched_full_part1_selected_220_seed42"
SELECTION="${RESULT_BASE}/step_matched_full_part1_screen_selection.json"
SUMMARY="${RESULT_BASE}/control_loss_vs_step_matched_full_part1_220_seed42.json"

test -r "${PYTHON}"
test -d "${ROUTES}"
test -r "${CONFIG}"
test -d "${BASELINE}"
test -r "${SELECTION}"
if [[ -e "${CANDIDATE}" || -e "${SUMMARY}" ]]; then
    echo "Refusing to mix with existing candidate or comparison output." >&2
    exit 1
fi
route_count="$(find "${ROUTES}" -maxdepth 1 -type f -name '*.xml' | wc -l)"
if [[ "${route_count}" -ne 220 ]]; then
    echo "Expected 220 routes, found ${route_count}." >&2
    exit 1
fi

checkpoint="$("${PYTHON}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"]["checkpoint"])' "${SELECTION}")"
test -r "${checkpoint}/latest"
echo "Using screen-selected checkpoint: ${checkpoint}"

cd "${REPO_ROOT}"
"${PYTHON}" -u start_eval.py \
    --mode student \
    --out-root "${CANDIDATE}" \
    --route-path "${ROUTES}" \
    --checkpoint "${checkpoint}" \
    --partition gpuA100x4 \
    --account bgpb-delta-gpu \
    --slurm-time 02:00:00 \
    --slurm-mem 40gb \
    --max-parallel-jobs 9 \
    --tries 3 \
    --seeds 42 \
    --world-port-start 20000 \
    --traffic-manager-port-start 40000 \
    --student-hydra-config "${CONFIG}"

"${PYTHON}" tools/compare_bench2drive_runs.py \
    --routes "${ROUTES}" \
    --baseline-res "${BASELINE}" \
    --candidate-res "${CANDIDATE}/simlingo_student/bench2drive/42/res" \
    --output "${SUMMARY}"

echo "Step-matched full-part1 220-route comparison written to ${SUMMARY}."
