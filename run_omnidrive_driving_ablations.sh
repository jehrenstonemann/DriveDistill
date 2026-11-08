#!/usr/bin/env bash
# Local/current-allocation launcher. Does not call sbatch or download anything.
set -euo pipefail
REPO_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$REPO_ROOT/env_project.sh"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export USE_TF=0 USE_FLAX=0 TOKENIZERS_PARALLELISM=false
export HYDRA_FULL_ERROR=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
cd "$REPO_ROOT"
exec "$STUDENT_PYTHON" -u -m simlingo_base_training.omnidrive_driving_ablations "$@"
