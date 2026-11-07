#!/bin/bash
#SBATCH --account=bgpb-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:1
#SBATCH --mem=120G
#SBATCH --time=48:00:00

set -euo pipefail

variant="${SIMLINGO_ABLATION_VARIANT:?Set SIMLINGO_ABLATION_VARIANT}"
case "${variant}" in
    gt_only)
        waypoint_weight=0.0
        vision_weight=0.0
        query_weight=0.0
        ;;
    gt_trajectory)
        waypoint_weight=1.0
        vision_weight=0.0
        query_weight=0.0
        ;;
    gt_vision)
        waypoint_weight=0.0
        vision_weight=0.5
        query_weight=0.0
        ;;
    gt_query)
        waypoint_weight=0.0
        vision_weight=0.0
        query_weight=0.5
        ;;
    *)
        echo "Unknown ablation variant: ${variant}" >&2
        exit 2
        ;;
esac

REPO_ROOT="${DRIVEDISTILL_REPO_ROOT:-${SLURM_SUBMIT_DIR:-/u/xhuang10/code/simlingo}}"
CONDA_ENV="${SIMLINGO_CONDA_ENV:-/u/xhuang10/.conda/envs/simlingo}"
TEACHER_CKPT="${SIMLINGO_TEACHER_CKPT:-${REPO_ROOT}/simlingo_weights/simlingo/checkpoints/epoch=013.ckpt}"
DATA_ROOT="${SIMLINGO_ABLATION_DATA_ROOT:-/projects/bgpb/xhuang10/simlingo_dataset/database/simlingo}"
OUTPUT_ROOT="${SIMLINGO_ABLATION_OUTPUT_ROOT:-/projects/bgpb/xhuang10/simlingo_offline_ablations}"
RUN_ROOT="${OUTPUT_ROOT}/${variant}_full_${SLURM_JOB_ID}"
RESUME_PATH="${SIMLINGO_ABLATION_RESUME_PATH:-}"
smoke_overrides=()
if [[ "${SIMLINGO_ABLATION_SMOKE:-0}" == "1" ]]; then
    RUN_ROOT="${OUTPUT_ROOT}/smoke/${variant}_${SLURM_JOB_ID}"
    smoke_overrides=(fast_dev_run=true)
fi

if [[ -e "${RUN_ROOT}" ]]; then
    echo "Refusing to reuse output directory: ${RUN_ROOT}" >&2
    exit 1
fi
test -r "${TEACHER_CKPT}/pytorch_model.pt"
test -d "${DATA_ROOT}/data/simlingo"
test -r "${REPO_ROOT}/data/augmented_templates/commentary_augmented.json"
test -r "${REPO_ROOT}/data/augmented_templates/lmdrive.json"
resume_overrides=()
if [[ -n "${RESUME_PATH}" ]]; then
    test -s "${RESUME_PATH}/checkpoint/mp_rank_00_model_states.pt"
    test -s "${RESUME_PATH}/checkpoint/zero_pp_rank_0_mp_rank_00_optim_states.pt"
    resume_overrides=(resume=true "resume_path=${RESUME_PATH//=/\\=}")
    echo "Resuming ${variant} from ${RESUME_PATH}"
fi

source "${SIMLINGO_CONDA_SH:-/sw/rh9.4/python/miniforge3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV}"
cd "${REPO_ROOT}"

export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export HYDRA_FULL_ERROR=1
export SIMLINGO_ABLATION_REQUIRE_ALL_ONLY=1
export WANDB_MODE=offline
export WANDB__SERVICE_WAIT=300
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=1
export MASTER_ADDR=localhost
export NCCL_DEBUG=WARN
export TRITON_CACHE_DIR="/tmp/${USER}/triton_${SLURM_JOB_ID}"
export TORCH_EXTENSIONS_DIR="/tmp/${USER}/torch_extensions_${SLURM_JOB_ID}"
export CC=gcc
export CXX=g++
export MAX_JOBS=8
export SIMLINGO_DATALOADER_PERSISTENT_WORKERS="${SIMLINGO_DATALOADER_PERSISTENT_WORKERS:-1}"
export SIMLINGO_DATALOADER_PREFETCH_FACTOR="${SIMLINGO_DATALOADER_PREFETCH_FACTOR:-1}"
export SIMLINGO_DATALOADER_TIMEOUT_SECONDS="${SIMLINGO_DATALOADER_TIMEOUT_SECONDS:-300}"
mkdir -p "${RUN_ROOT}/logs" "${TRITON_CACHE_DIR}" "${TORCH_EXTENSIONS_DIR}"

teacher_ckpt_hydra="${TEACHER_CKPT//=/\\=}"
python -u simlingo_base_training/train_distill.py \
    experiment=distill_custom_timm \
    model.distill_gt_w=1.0 \
    "model.distill_waypoint_w=${waypoint_weight}" \
    "model.distill_vision_w=${vision_weight}" \
    "model.distill_query_w=${query_weight}" \
    "model.teacher_ckpt=${teacher_ckpt_hydra}" \
    "data_module.base_dataset.data_path=${DATA_ROOT}" \
    "data_module.base_dataset.bucket_path=${DATA_ROOT}" \
    '~data_module.train_partitions' \
    '+data_module.train_partitions={all:1.0}' \
    "data_module.num_workers=${SIMLINGO_ABLATION_NUM_WORKERS:-8}" \
    seed=42 \
    gpus=1 \
    max_epochs=16 \
    val_every_n_epochs=2 \
    "${smoke_overrides[@]}" \
    "${resume_overrides[@]}" \
    enable_wandb=false \
    "name=offline_ablation_${variant}" \
    "hydra.run.dir=${RUN_ROOT}"
