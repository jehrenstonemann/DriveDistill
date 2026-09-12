#!/bin/bash
#SBATCH --account=bgpb-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=120G
#SBATCH --time=1-11:00:00

set -euo pipefail

if [[ "$#" -ne 1 ]]; then
    echo "Usage: $0 {control_loss_no_correction|full_part1_no_correction|full_part1_correction|full_part1_smoke}" >&2
    exit 2
fi

CELL="$1"
REPO_ROOT="/u/xhuang10/code/simlingo"
CONTROL_OFFLINE_ROOT="/projects/bgpb/xhuang10/simlingo_dataset/database/simlingo"
FULL_SQFS_ROOT="/scratch/bgpb/xhuang10/simlingo_full_part1/sqfs"
MISTAKE_DATA_ROOT="/projects/bgpb/xhuang10/simlingo_mistake_centered/data"
MISTAKE_DATASET="${MISTAKE_DATA_ROOT}/data/simlingo/on_policy"
STUDENT_CKPT="/projects/bgpb/checkpoints/epoch=015.ckpt"
TEACHER_CKPT="${REPO_ROOT}/simlingo_weights/simlingo/checkpoints/epoch=013.ckpt"
RUN_BASE="/projects/bgpb/xhuang10/simlingo_mistake_centered/offline_anchor_comparison"
RUN_ROOT="${RUN_BASE}/${CELL}"
STUDENT_CKPT_HYDRA="${STUDENT_CKPT//=/\\=}"

case "${CELL}" in
    control_loss_no_correction)
        EXPERIMENT="mistake_centered_native_long_custom_timm"
        OFFLINE_ROOT="${CONTROL_OFFLINE_ROOT}"
        CORRECTION_WEIGHT="0.0"
        ;;
    full_part1_no_correction)
        EXPERIMENT="mistake_centered_full_part1_native"
        OFFLINE_ROOT="/"
        CORRECTION_WEIGHT="0.0"
        ;;
    full_part1_correction)
        EXPERIMENT="mistake_centered_full_part1_native"
        OFFLINE_ROOT="/"
        CORRECTION_WEIGHT="0.2"
        ;;
    full_part1_smoke)
        EXPERIMENT="mistake_centered_full_part1_native"
        OFFLINE_ROOT="/"
        CORRECTION_WEIGHT="0.2"
        ;;
    *)
        echo "Unknown comparison cell: ${CELL}" >&2
        exit 2
        ;;
esac

if [[ "${CELL}" == full_part1_* && "${SIMLINGO_SQFS_MOUNTED:-0}" != "1" ]]; then
    expected_sizes=(
        45916934144 50615300096 50372460544 49789550592 51515068416
        51745517568 51493310464 51608264704 50928250880 51685928960
    )
    overlay_args=()
    for index in $(seq 0 9); do
        shard="${FULL_SQFS_ROOT}/dataset_${index}.sqfs"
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
        "${FULL_SQFS_ROOT}/dataset_0.sqfs" \
        /bin/bash "${REPO_ROOT}/train_offline_anchor_comparison.sh" "${CELL}"
fi

if [[ -e "${RUN_ROOT}/checkpoints/epoch=000.ckpt" ]]; then
    echo "Refusing to overwrite completed cell: ${RUN_ROOT}" >&2
    exit 1
fi

test -r "${STUDENT_CKPT}"
test -r "${TEACHER_CKPT}"
test -d "${OFFLINE_ROOT}"

if [[ "${CELL}" == full_part1_* ]]; then
    test "${SIMLINGO_SQFS_MOUNTED:-0}" = "1"
    test -d /data/simlingo
fi

/u/xhuang10/.conda/envs/simlingo/bin/python "${REPO_ROOT}/tools/validate_mistake_dataset.py" \
    "${MISTAKE_DATASET}" \
    --min-routes 50 \
    --min-frames 8000 \
    --min-usable-frames 2000

source /sw/rh9.4/python/miniforge3/etc/profile.d/conda.sh
conda activate /u/xhuang10/.conda/envs/simlingo
cd "${REPO_ROOT}"

export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export SIMLINGO_OFFLINE_DATA_PATH="${OFFLINE_ROOT}"
export SIMLINGO_MISTAKE_DATA_ROOT="${MISTAKE_DATA_ROOT}"
export SIMLINGO_TEACHER_CKPT="${TEACHER_CKPT}"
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
mkdir -p "${RUN_ROOT}/logs" "${TRITON_CACHE_DIR}" "${TORCH_EXTENSIONS_DIR}"

training_overrides=()
if [[ "${CELL}" == "full_part1_smoke" ]]; then
    training_overrides+=(fast_dev_run=true debug=true)
fi

python -u simlingo_base_training/train_distill.py \
    experiment="${EXPERIMENT}" \
    "checkpoint=${STUDENT_CKPT_HYDRA}" \
    model.distill_waypoint_w="${CORRECTION_WEIGHT}" \
    gpus=1 \
    max_epochs=1 \
    val_every_n_epochs=1 \
    name="${CELL}" \
    hydra.run.dir="${RUN_ROOT}" \
    "${training_overrides[@]}"
