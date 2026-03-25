#!/bin/bash

export REPO_ROOT="/ocean/projects/cis260009p/huaz/project/simlingo"
export WORK_DIR="/ocean/projects/cis260009p/huaz/project/simlingo"
export CARLA_ROOT="${REPO_ROOT}/software/carla0915"


export PYTHONPATH="${CARLA_ROOT}/PythonAPI/carla/":${PYTHONPATH}
export PYTHONPATH="${WORK_DIR}":${PYTHONPATH}

# 分布式与多卡同步设置
export MASTER_ADDR=localhost
export NCCL_DEBUG=INFO

# CPU 并行控制：锁定为申请的nproc
export OMP_NUM_THREADS=5
export OPENBLAS_NUM_THREADS=1

# 日志工具设置
export WANDB__SERVICE_WAIT=300

export WANDB_MODE=offline
cd ${WORK_DIR}

# python -m debugpy --listen 0.0.0.0:5678 --wait-for-client  ${WORK_DIR}/simlingo_training/train.py \
#     experiment=simlingo_seed1

python  ${WORK_DIR}/simlingo_base_training/train_distill.py \
    experiment=distill_custom_timm
# simlingo_base_subset_custom_timm
# simlingo_base_subset_llava_vision_only
# simlingo_base_subset_resnet
#simlingo_base_subset_custom_timm_distill
# -m debugpy --listen 0.0.0.0:5678 --wait-for-client