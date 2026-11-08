#!/usr/bin/env bash
# One GPU per cache or train->eval task; all extraction stays on node-local /tmp.
#SBATCH --account=bgpb-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --mem=64g
#SBATCH --time=48:00:00
set -euo pipefail
# Slurm executes a spooled copy; --chdir supplied by the submitter is authoritative.
REPO_ROOT=$PWD
if [[ $# != 3 ]]; then
    echo "Usage: $0 CONFIG RUN_DIR cache|VARIANT" >&2
    exit 2
fi
module load pytorch-conda/2.8
config=$1
run_dir=$2
variant=$3
stage=(--require-cache --experiments "$variant")
case "$variant" in
    cache|cache_planning) stage=(--cache-only) ;;
    cache_features) stage=(--cache-only --experiments gt_visual,gt_carrier,gt_state) ;;
esac
exec bash "$REPO_ROOT/run_omnidrive_driving_ablations.sh" \
    --config "$config" --run-dir "$run_dir" --resume \
    --data-root "/tmp/omnidrive_ablation_job_${SLURM_JOB_ID:?}" "${stage[@]}"
