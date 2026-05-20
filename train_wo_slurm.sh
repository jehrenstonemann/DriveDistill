#!/bin/bash
#SBATCH --job-name=simlingo_train
#SBATCH --account=bgpb-delta-gpu       
#SBATCH --partition=gpuA100x4 
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64           
#SBATCH --gpus-per-node=4
#SBATCH --mem=128g                 
#SBATCH --time=36:00:00                 



cd /u/zhua/simlingo
module load pytorch-conda/2.8
conda activate /u/zhua/simlingo/venv/

nproc
nvidia-smi
# bash copy_dataset.sh
# bash copy_vqa.sh


export REPO_ROOT="/u/zhua/simlingo"
export WORK_DIR="/u/zhua/simlingo"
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

# python  ${WORK_DIR}/simlingo_base_training/train_distill.py \
#      experiment=distill_custom_timm




torchrun --standalone --nproc_per_node=1 ${WORK_DIR}/simlingo_base_training/train_distill_language.py \
    experiment=distill_language \
    output_root=/work/hdd/bgpb/zhua/lang_distill/


# torchrun --standalone --nproc_per_node=1 ${WORK_DIR}/simlingo_base_training/train_distill.py \
#     experiment=distill_custom_timm \
#     output_root=/work/hdd/bgpb/zhua/



# simlingo_base_subset_custom_timm
# simlingo_base_subset_llava_vision_only
# simlingo_base_subset_resnet
#simlingo_base_subset_custom_timm_distill
# -m debugpy --listen 0.0.0.0:5678 --wait-for-client