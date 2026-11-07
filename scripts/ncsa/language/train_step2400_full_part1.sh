#!/bin/bash
#SBATCH --job-name=lang_step2400_p1
#SBATCH --account=bgpb-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:2
#SBATCH --mem=220G
#SBATCH --time=24:00:00
#SBATCH --signal=USR1@900
#SBATCH --requeue
#SBATCH --output=/projects/bgpb/xhuang10/language_retrain_step2400/logs/train_%j.out
#SBATCH --error=/projects/bgpb/xhuang10/language_retrain_step2400/logs/train_%j.err

set -euo pipefail

# Slurm copies the submitted script into /var/spool/slurmd, so BASH_SOURCE
# cannot be used to infer the repository location inside a batch job.
REPO_ROOT="${DRIVEDISTILL_REPO_ROOT:-${SLURM_SUBMIT_DIR:-/u/xhuang10/code/simlingo}}"
test -r "${REPO_ROOT}/scripts/ncsa/language/train_step2400_full_part1.sh"
if [[ -n "${SIMLINGO_LANGUAGE_SMOKE_OUT:-}" ]]; then
    test -r "${SIMLINGO_LANGUAGE_SMOKE_OUT}"
    test -r "${SIMLINGO_LANGUAGE_SMOKE_ERR}"
    grep -Fq 'train/loss_step' "${SIMLINGO_LANGUAGE_SMOKE_OUT}"
    grep -Fq "max_steps=${SIMLINGO_LANGUAGE_SMOKE_STEPS}" "${SIMLINGO_LANGUAGE_SMOKE_ERR}"
    if [[ -n "${SIMLINGO_LANGUAGE_SMOKE_RESUME_PATH:-}" ]]; then
        grep -Fq "Restoring full training state from ${SIMLINGO_LANGUAGE_SMOKE_RESUME_PATH}" "${SIMLINGO_LANGUAGE_SMOKE_OUT}"
    fi
    echo "One-step smoke validation passed: ${SIMLINGO_LANGUAGE_SMOKE_OUT}"
fi
SQFS_ROOT="${SIMLINGO_SQFS_ROOT:-/scratch/bgpb/xhuang10/simlingo_full_part1/sqfs}"
LANGUAGE_DATA_ROOT="${SIMLINGO_LANGUAGE_DATA_ROOT:-/projects/bgpb/xhuang10/simlingo_language_data/full_part1}"
COMMENTARY_SQFS="${SIMLINGO_COMMENTARY_SQFS:-${LANGUAGE_DATA_ROOT}/commentary_training.sqfs}"
STUDENT_CKPT="${SIMLINGO_STUDENT_CKPT:-/projects/bgpb/xhuang10/simlingo_mistake_centered/step_matched_full_part1/train/checkpoints/epoch=000-step=002400.ckpt}"
TEACHER_CKPT="${SIMLINGO_TEACHER_CKPT:-${REPO_ROOT}/simlingo_weights/simlingo/checkpoints/epoch=013.ckpt}"
RUN_ROOT="${SIMLINGO_LANGUAGE_RUN_ROOT:-/projects/bgpb/xhuang10/language_retrain_step2400/train}"
CONDA_ENV="${SIMLINGO_CONDA_ENV:-/u/xhuang10/.conda/envs/simlingo}"
EXPERIMENT="${SIMLINGO_LANGUAGE_EXPERIMENT:-distill_language}"
RUN_NAME="${SIMLINGO_LANGUAGE_RUN_NAME:-step2400_full_part1_retrain}"
MAX_EPOCHS="${SIMLINGO_LANGUAGE_MAX_EPOCHS:-10}"
MAX_STEPS="${SIMLINGO_LANGUAGE_MAX_STEPS:-52050}"
CHECKPOINT_INTERVAL="${SIMLINGO_LANGUAGE_CHECKPOINT_INTERVAL:-10410}"
RESUME_PATH="${SIMLINGO_LANGUAGE_RESUME_PATH:-}"
NUM_WORKERS="${SIMLINGO_LANGUAGE_NUM_WORKERS:-2}"
DATALOADER_TIMEOUT_SECONDS="${SIMLINGO_DATALOADER_TIMEOUT_SECONDS:-300}"
DATALOADER_PREFETCH_FACTOR="${SIMLINGO_DATALOADER_PREFETCH_FACTOR:-1}"
DATALOADER_PERSISTENT_WORKERS="${SIMLINGO_DATALOADER_PERSISTENT_WORKERS:-1}"

if [[ "${SIMLINGO_SQFS_MOUNTED:-0}" != "1" ]]; then
    expected_sizes=(
        45916934144 50615300096 50372460544 49789550592 51515068416
        51745517568 51493310464 51608264704 50928250880 51685928960
    )
    overlay_args=()
    for index in $(seq 0 9); do
        shard="${SQFS_ROOT}/dataset_${index}.sqfs"
        test -r "${shard}"
        actual_size="$(stat -c %s "${shard}")"
        if [[ "${actual_size}" -ne "${expected_sizes[$index]}" ]]; then
            echo "Size mismatch for ${shard}: ${actual_size} != ${expected_sizes[$index]}" >&2
            exit 1
        fi
        if [[ "${index}" -gt 0 ]]; then
            overlay_args+=(--overlay "${shard}:ro")
        fi
    done
    test -r "${COMMENTARY_SQFS}"
    overlay_args+=(--overlay "${COMMENTARY_SQFS}:ro")

    exec apptainer exec \
        --nv \
        --writable-tmpfs \
        --bind /bin:/bin:ro \
        --bind /usr:/usr:ro \
        --bind /lib:/lib:ro \
        --bind /lib64:/lib64:ro \
        --bind /etc:/etc:ro \
        --bind /opt:/opt:ro \
        --bind /u:/u \
        --bind /projects:/projects \
        --bind /scratch:/scratch \
        --bind /sw:/sw \
        --bind /tmp:/tmp \
        --env SIMLINGO_SQFS_MOUNTED=1 \
        "${overlay_args[@]}" \
        "${SQFS_ROOT}/dataset_0.sqfs" \
        /bin/bash "${REPO_ROOT}/scripts/ncsa/language/train_step2400_full_part1.sh"
fi

if [[ -e "${RUN_ROOT}" ]]; then
    if [[ "${SLURM_RESTART_COUNT:-0}" -gt 0 ]] && compgen -G "${RUN_ROOT}/hpc_ckpt_*.ckpt" > /dev/null; then
        echo "Resuming Slurm-requeued run from ${RUN_ROOT}."
        # Lightning discovers the newest HPC checkpoint in RUN_ROOT. Do not
        # override it with the checkpoint used for the original manual resume.
        RESUME_PATH=""
    elif [[ "${SLURM_RESTART_COUNT:-0}" -gt 0 ]] && [[ -r "${RUN_ROOT}/checkpoints/last.ckpt/latest" ]]; then
        RESUME_PATH="${RUN_ROOT}/checkpoints/last.ckpt"
        echo "Resuming Slurm-requeued run from periodic checkpoint ${RESUME_PATH}."
    else
        echo "Refusing to reuse output directory without a Slurm HPC checkpoint: ${RUN_ROOT}" >&2
        exit 1
    fi
fi
[[ "${NUM_WORKERS}" =~ ^[0-9]+$ ]]
[[ "${DATALOADER_TIMEOUT_SECONDS}" =~ ^[1-9][0-9]*$ ]]
[[ "${DATALOADER_PREFETCH_FACTOR}" =~ ^[1-9][0-9]*$ ]]
[[ "${DATALOADER_PERSISTENT_WORKERS}" == "0" || "${DATALOADER_PERSISTENT_WORKERS}" == "1" ]]
if [[ -n "${RESUME_PATH}" ]]; then
    test -d "${RESUME_PATH}"
    test -r "${RESUME_PATH}/latest"
    echo "Restoring full training state from ${RESUME_PATH}."
fi
test -d /data/simlingo
test -r /data/simlingo/training_1_scenario
test -r "${STUDENT_CKPT}"
test -r "${TEACHER_CKPT}"
test -r "${LANGUAGE_DATA_ROOT}/buckets/buckets_paths.pkl"
test -d /commentary/simlingo

source /sw/rh9.4/python/miniforge3/etc/profile.d/conda.sh
conda activate "${CONDA_ENV}"
cd "${REPO_ROOT}"

export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export HYDRA_FULL_ERROR=1
export SIMLINGO_STUDENT_CKPT="${STUDENT_CKPT}"
export SIMLINGO_TEACHER_CKPT="${TEACHER_CKPT}"
export SIMLINGO_OFFLINE_DATA_PATH=/
export SIMLINGO_BUCKET_PATH="${LANGUAGE_DATA_ROOT}/buckets"
export SIMLINGO_LANGUAGE_LABEL_ROOT=/
export WANDB_MODE=offline
export WANDB__SERVICE_WAIT=300
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=1
export MASTER_ADDR=localhost
export NCCL_DEBUG=WARN
export NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_ENABLE_MONITORING=1
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC="${DATALOADER_TIMEOUT_SECONDS}"
export TOKENIZERS_PARALLELISM=false
export SIMLINGO_DATALOADER_PERSISTENT_WORKERS="${DATALOADER_PERSISTENT_WORKERS}"
export SIMLINGO_DATALOADER_TIMEOUT_SECONDS="${DATALOADER_TIMEOUT_SECONDS}"
export SIMLINGO_DATALOADER_PREFETCH_FACTOR="${DATALOADER_PREFETCH_FACTOR}"
export TRITON_CACHE_DIR="/tmp/${USER}/triton_${SLURM_JOB_ID}"
export TORCH_EXTENSIONS_DIR="/tmp/${USER}/torch_extensions_${SLURM_JOB_ID}"
export CC=gcc
export CXX=g++
export MAX_JOBS=8
mkdir -p "${RUN_ROOT}/logs" "${TRITON_CACHE_DIR}" "${TORCH_EXTENSIONS_DIR}"
echo "DataLoader: workers=${NUM_WORKERS} prefetch=${DATALOADER_PREFETCH_FACTOR} timeout=${DATALOADER_TIMEOUT_SECONDS}s persistent=${DATALOADER_PERSISTENT_WORKERS}"

train_args=(
    "experiment=${EXPERIMENT}"
    gpus=2
    "data_module.num_workers=${NUM_WORKERS}"
    "max_epochs=${MAX_EPOCHS}"
    "max_steps=${MAX_STEPS}"
    "checkpoint_every_n_train_steps=${CHECKPOINT_INTERVAL}"
    val_every_n_epochs=2
    enable_wandb=false
    "name=${RUN_NAME}"
    "hydra.run.dir=${RUN_ROOT}"
)
if [[ -n "${RESUME_PATH}" ]]; then
    # Hydra parses '=' as override syntax even inside a quoted shell argument.
    # DeepSpeed checkpoint names contain epoch=... and step=..., so escape
    # those characters for Hydra's parser while preserving the real path.
    train_args+=(resume=true "resume_path=${RESUME_PATH//=/\\=}")
fi

python -u -m simlingo_base_training.train_distill_language "${train_args[@]}"
