#!/bin/bash
#SBATCH --job-name=opd_step_screen
#SBATCH --account=bgpb-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=/projects/bgpb/xhuang10/simlingo_mistake_centered/offline_anchor_comparison/logs/step_screen_%j.out
#SBATCH --error=/projects/bgpb/xhuang10/simlingo_mistake_centered/offline_anchor_comparison/logs/step_screen_%j.err

set -euo pipefail

REPO_ROOT="/u/xhuang10/code/simlingo"
PYTHON="/u/xhuang10/.conda/envs/simlingo/bin/python"
ROUTES="${REPO_ROOT}/data/on_policy_routes/mistake_centered_screen"
CONFIG="${REPO_ROOT}/simlingo_base_training/config/experiment/distill_custom_timm.yaml"
CHECKPOINT_ROOT="/projects/bgpb/xhuang10/simlingo_mistake_centered/step_matched_full_part1/train/checkpoints"
RESULT_ROOT="${REPO_ROOT}/eval_results/Bench2Drive/step_matched_full_part1_screen"
SELECTION="${REPO_ROOT}/eval_results/Bench2Drive/step_matched_full_part1_screen_selection.json"

test -r "${PYTHON}"
test -d "${ROUTES}"
test -r "${CONFIG}"
if [[ -e "${SELECTION}" ]]; then
    echo "Refusing to overwrite selection: ${SELECTION}" >&2
    exit 1
fi

cd "${REPO_ROOT}"
for step in 1200 2400 3600; do
    printf -v padded_step '%06d' "${step}"
    checkpoint="${CHECKPOINT_ROOT}/epoch=000-step=${padded_step}.ckpt"
    test -r "${checkpoint}/latest"
    "${PYTHON}" -u start_eval.py \
        --mode student \
        --out-root "${RESULT_ROOT}/step_${step}" \
        --route-path "${ROUTES}" \
        --checkpoint "${checkpoint}" \
        --partition gpuA100x4 \
        --account bgpb-delta-gpu \
        --slurm-time 02:00:00 \
        --slurm-mem 40gb \
        --max-parallel-jobs 9 \
        --tries 3 \
        --seeds 1 2 3 4 5 \
        --student-hydra-config "${CONFIG}"
done

"${PYTHON}" tools/select_step_matched_checkpoint.py \
    --routes "${ROUTES}" \
    --checkpoint-root "${CHECKPOINT_ROOT}" \
    --result-root "${RESULT_ROOT}" \
    --steps 1200 2400 3600 \
    --seeds 1 2 3 4 5 \
    --output "${SELECTION}"
