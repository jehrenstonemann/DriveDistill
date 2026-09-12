#!/bin/bash
#SBATCH --job-name=simlingo_native_long
#SBATCH --account=bgpb-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=120G
#SBATCH --time=48:00:00
#SBATCH --output=/projects/bgpb/xhuang10/simlingo_mistake_centered/run_2_native_long/logs/train_%j.out
#SBATCH --error=/projects/bgpb/xhuang10/simlingo_mistake_centered/run_2_native_long/logs/train_%j.err

set -euo pipefail

REPO_ROOT="/u/xhuang10/code/simlingo"
OFFLINE_DATA_ROOT="/projects/bgpb/xhuang10/simlingo_dataset/database/simlingo"
MISTAKE_DATA_ROOT="/projects/bgpb/xhuang10/simlingo_mistake_centered/data"
MISTAKE_DATASET="${MISTAKE_DATA_ROOT}/data/simlingo/on_policy"
STUDENT_CKPT="/projects/bgpb/checkpoints/epoch=015.ckpt"
TEACHER_CKPT="${REPO_ROOT}/simlingo_weights/simlingo/checkpoints/epoch=013.ckpt"
RUN_ROOT="/projects/bgpb/xhuang10/simlingo_mistake_centered/run_2_native_long"
STUDENT_CKPT_HYDRA="${STUDENT_CKPT//=/\\=}"

/u/xhuang10/.conda/envs/simlingo/bin/python "${REPO_ROOT}/tools/validate_mistake_dataset.py" \
    "${MISTAKE_DATASET}" \
    --min-routes 50 \
    --min-frames 8000 \
    --min-usable-frames 2000

source /sw/rh9.4/python/miniforge3/etc/profile.d/conda.sh
conda activate /u/xhuang10/.conda/envs/simlingo
cd "${REPO_ROOT}"

export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export SIMLINGO_OFFLINE_DATA_PATH="${OFFLINE_DATA_ROOT}"
export SIMLINGO_MISTAKE_DATA_ROOT="${MISTAKE_DATA_ROOT}"
export SIMLINGO_TEACHER_CKPT="${TEACHER_CKPT}"
export WANDB_MODE=offline
export WANDB__SERVICE_WAIT=300
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=1
export MASTER_ADDR=localhost
export NCCL_DEBUG=WARN
export TRITON_CACHE_DIR="/tmp/${USER}/triton_${SLURM_JOB_ID}"
mkdir -p "${RUN_ROOT}/logs" "${TRITON_CACHE_DIR}"

python -u simlingo_base_training/train_distill.py \
    experiment=mistake_centered_native_long_custom_timm \
    "checkpoint=${STUDENT_CKPT_HYDRA}" \
    gpus=1 \
    max_epochs=12 \
    val_every_n_epochs=1 \
    name=mistake_centered_native_long \
    hydra.run.dir="${RUN_ROOT}"
