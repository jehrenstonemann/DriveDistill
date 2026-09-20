#!/bin/bash
#SBATCH --job-name=opd_step2400_vl_latency
#SBATCH --account=bgpb-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=/u/xhuang10/code/simlingo/.pipeline_state/step2400_vl_latency_%j.out
#SBATCH --error=/u/xhuang10/code/simlingo/.pipeline_state/step2400_vl_latency_%j.err

set -euo pipefail

REPO_ROOT="/u/xhuang10/code/simlingo"
SAMPLE_ROOT="${SIMLINGO_BENCHMARK_SAMPLE_ROOT:-/projects/bgpb/xhuang10/simlingo_mistake_centered/data/data/simlingo/on_policy/baseline_epoch_015_seed_1/rollouts/TownOnPolicy_route_2606}"
DRIVING_CKPT="${SIMLINGO_STUDENT_CKPT:-/projects/bgpb/xhuang10/simlingo_mistake_centered/step_matched_full_part1/train/checkpoints/epoch=000-step=002400.ckpt}"
LANGUAGE_CKPT="${SIMLINGO_LANGUAGE_CKPT:-/work/hdd/bgpb/zhua/lang_distill/outputs/true_523/checkpoints/epoch=009.ckpt}"
DRIVING_CONFIG="${SIMLINGO_BASE_HYDRA_CONFIG:-${REPO_ROOT}/simlingo_base_training/config/experiment/distill_custom_timm.yaml}"
RESULT="${SIMLINGO_BENCHMARK_OUTPUT:-${REPO_ROOT}/eval_results/Bench2Drive/step2400_inference_a100_20token_sdpa_driving_preserved.json}"

test -r "${DRIVING_CKPT}/latest"
test -r "${LANGUAGE_CKPT}/latest"
test -r "${REPO_ROOT}/simlingo_base_training/models/language_runtime.py"
test -r "${SAMPLE_ROOT}/rgb/0050.jpg"
test -r "${SAMPLE_ROOT}/measurements/0050.json.gz"
if [[ -e "${RESULT}" ]]; then
    echo "Refusing to overwrite ${RESULT}" >&2
    exit 1
fi

source /sw/rh9.4/python/miniforge3/etc/profile.d/conda.sh
conda activate /u/xhuang10/.conda/envs/simlingo
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/team_code:${REPO_ROOT}/Bench2Drive/leaderboard:${REPO_ROOT}/Bench2Drive/scenario_runner:/u/xhuang10/software/carla0915/PythonAPI/carla:${PYTHONPATH:-}"
export SIMLINGO_DEBUG=0
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export TRITON_CACHE_DIR="/tmp/${USER}/step2400_vl_latency_${SLURM_JOB_ID}"
export TORCH_EXTENSIONS_DIR="/tmp/${USER}/step2400_vl_latency_extensions_${SLURM_JOB_ID}"
mkdir -p "${TRITON_CACHE_DIR}" "${TORCH_EXTENSIONS_DIR}"

python -u tools/benchmark_on_policy_language_inference.py \
    --driving-checkpoint "${DRIVING_CKPT}" \
    --language-checkpoint "${LANGUAGE_CKPT}" \
    --driving-config "${DRIVING_CONFIG}" \
    --sample-rgb "${SAMPLE_ROOT}/rgb/0050.jpg" \
    --sample-measurement "${SAMPLE_ROOT}/measurements/0050.json.gz" \
    --max-new-tokens 20 \
    --attention-implementation sdpa \
    --output "${RESULT}"
