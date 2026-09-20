#!/bin/bash
#SBATCH --job-name=opd_full_p1_3600
#SBATCH --account=bgpb-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=120G
#SBATCH --time=04:00:00
#SBATCH --output=/projects/bgpb/xhuang10/simlingo_mistake_centered/offline_anchor_comparison/logs/step_matched_%j.out
#SBATCH --error=/projects/bgpb/xhuang10/simlingo_mistake_centered/offline_anchor_comparison/logs/step_matched_%j.err

set -euo pipefail

mode="${1:-train}"
case "${mode}" in
    smoke)
        max_steps=2
        checkpoint_interval=2
        ;;
    train)
        max_steps=3600
        checkpoint_interval=1200
        ;;
    *)
        echo "Usage: $0 [smoke|train]" >&2
        exit 2
        ;;
esac

REPO_ROOT="/u/xhuang10/code/simlingo"
SQFS_ROOT="/scratch/bgpb/xhuang10/simlingo_full_part1/sqfs"
MISTAKE_DATA_ROOT="/projects/bgpb/xhuang10/simlingo_mistake_centered/data"
STUDENT_CKPT="/projects/bgpb/checkpoints/epoch=015.ckpt"
TEACHER_CKPT="${REPO_ROOT}/simlingo_weights/simlingo/checkpoints/epoch=013.ckpt"
RUN_ROOT="/projects/bgpb/xhuang10/simlingo_mistake_centered/step_matched_full_part1/${mode}"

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
        /bin/bash "${REPO_ROOT}/scripts/ncsa/on_policy/train_step_matched_full_part1.sh" "${mode}"
fi

if [[ -e "${RUN_ROOT}" ]]; then
    echo "Refusing to reuse output directory: ${RUN_ROOT}" >&2
    exit 1
fi
test -d /data/simlingo
test -r "${STUDENT_CKPT}"
test -r "${TEACHER_CKPT}"

/u/xhuang10/.conda/envs/simlingo/bin/python "${REPO_ROOT}/tools/validate_mistake_dataset.py" \
    "${MISTAKE_DATA_ROOT}/data/simlingo/on_policy" \
    --min-routes 50 --min-frames 8000 --min-usable-frames 2000

source /sw/rh9.4/python/miniforge3/etc/profile.d/conda.sh
conda activate /u/xhuang10/.conda/envs/simlingo
cd "${REPO_ROOT}"

export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export SIMLINGO_OFFLINE_DATA_PATH=/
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

student_ckpt_hydra="${STUDENT_CKPT//=/\\=}"
python -u simlingo_base_training/train_distill.py \
    experiment=mistake_centered_full_part1_native \
    "checkpoint=${student_ckpt_hydra}" \
    model.distill_waypoint_w=0.2 \
    model.scheduler_total_steps=43296 \
    gpus=1 \
    max_epochs=1 \
    "max_steps=${max_steps}" \
    "checkpoint_every_n_train_steps=${checkpoint_interval}" \
    val_every_n_epochs=1 \
    "name=step_matched_full_part1_${mode}" \
    "hydra.run.dir=${RUN_ROOT}"
