#!/usr/bin/env bash
# Run inside an allocated GPU environment with the SimLingo Python environment active.
set -euo pipefail

required=(
    SIMLINGO_STUDENT_CKPT
    SIMLINGO_TEACHER_CKPT
    SIMLINGO_OFFLINE_DATA_PATH
    SIMLINGO_BUCKET_PATH
    SIMLINGO_MISTAKE_DATA_ROOT
    SIMLINGO_RUN_ROOT
)
for name in "${required[@]}"; do
    if [[ -z "${!name:-}" ]]; then
        echo "Set ${name} before running this script." >&2
        exit 2
    fi
done

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
python_bin="${SIMLINGO_PYTHON:-python}"
experiment="${SIMLINGO_EXPERIMENT:-mistake_centered_native_long_custom_timm}"
max_epochs="${SIMLINGO_MAX_EPOCHS:-12}"
correction_weight="${SIMLINGO_CORRECTION_WEIGHT:-0.2}"

command -v "${python_bin}" >/dev/null
test -r "${SIMLINGO_STUDENT_CKPT}"
test -r "${SIMLINGO_TEACHER_CKPT}"
test -d "${SIMLINGO_OFFLINE_DATA_PATH}"
test -d "${SIMLINGO_MISTAKE_DATA_ROOT}/data/simlingo/on_policy"
if [[ -e "${SIMLINGO_RUN_ROOT}" ]]; then
    echo "Refusing to reuse an existing run directory: ${SIMLINGO_RUN_ROOT}" >&2
    exit 1
fi

"${python_bin}" "${repo_root}/tools/validate_mistake_dataset.py" \
    "${SIMLINGO_MISTAKE_DATA_ROOT}/data/simlingo/on_policy" \
    --min-routes 50 --min-frames 8000 --min-usable-frames 2000

export PYTHONPATH="${repo_root}:${PYTHONPATH:-}"
export WANDB_MODE="${WANDB_MODE:-offline}"
# Cluster compiler wrappers are not necessarily visible inside data-only containers.
export CC="${SIMLINGO_CC:-gcc}"
export CXX="${SIMLINGO_CXX:-g++}"
command -v "${CC}" >/dev/null
command -v "${CXX}" >/dev/null

student_ckpt_hydra="${SIMLINGO_STUDENT_CKPT//=/\\=}"
cd "${repo_root}"
"${python_bin}" -u simlingo_base_training/train_distill.py \
    "experiment=${experiment}" \
    "checkpoint=${student_ckpt_hydra}" \
    "model.distill_waypoint_w=${correction_weight}" \
    gpus=1 \
    "max_epochs=${max_epochs}" \
    val_every_n_epochs=1 \
    name=on_policy_trajectory_distillation \
    "hydra.run.dir=${SIMLINGO_RUN_ROOT}"
