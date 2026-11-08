#!/bin/bash
#SBATCH --job-name=nusc_language
#SBATCH --account=bgpb-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --mem=64g
#SBATCH --time=24:00:00

set -euo pipefail
source "${REPO_ROOT:-/projects/bgpb/zhua/DriveDistill}/env_project.sh"

REPO_ROOT=${REPO_ROOT:-/projects/bgpb/zhua/DriveDistill}
RUNTIME_ROOT=${RUNTIME_ROOT:-/projects/bgpb/zhua/Depth-Alignment-AV/simlingo_omnidrive_runtime}
NUSCENES_SQFS_ROOT=${NUSCENES_SQFS_ROOT:-/work/hdd/bgpb/nuscene_raw}
MANIFEST_DIR=${MANIFEST_DIR:-${RUNTIME_ROOT}/manifests_canbus}
TEACHER_CACHE=${TEACHER_CACHE:-${RUNTIME_ROOT}/teacher_cache/trainval_canbus}
OUTPUT_ROOT=${OUTPUT_ROOT:-${RUNTIME_ROOT}/training_outputs}
VQA_ZIP=${VQA_ZIP:-/projects/bgpb/zhua/Depth-Alignment-AV/omni_vqa/data_nusc.zip}
TOKENIZER_PATH=${TOKENIZER_PATH:-${RUNTIME_ROOT}/model_assets/pretrain_qformer}
LANGUAGE_TEACHER_CACHE=${LANGUAGE_TEACHER_CACHE:-${RUNTIME_ROOT}/language_teacher_cache/teacher_forcing}
LANGUAGE_KL_WEIGHT=${LANGUAGE_KL_WEIGHT:-0.1}
LANGUAGE_KL_WARMUP_FRACTION=${LANGUAGE_KL_WARMUP_FRACTION:-0.1}
LANGUAGE_CE_WEIGHT=${LANGUAGE_CE_WEIGHT:-1.0}
STUDENT_ENV=${STUDENT_ENV:-/projects/bgpb/zhua/DriveDistill/.envs/student}
NUSCENES_ROOT=${SLURM_TMPDIR:-/tmp/simlingo_language_${SLURM_JOB_ID:-local}}/nuscenes
VQA_TMP_ROOT=${SLURM_TMPDIR:-/tmp/simlingo_language_${SLURM_JOB_ID:-local}}/omni_vqa
NUSCENES_SQFS_COUNT=${NUSCENES_SQFS_COUNT:-10}
SMOKE_SAMPLES=${SMOKE_SAMPLES:-2}
LANGUAGE_TRAIN_MODE=${LANGUAGE_TRAIN_MODE:-on_policy}
case "$LANGUAGE_TRAIN_MODE" in
    on_policy)
        ON_POLICY_INIT_CKPT=${ON_POLICY_INIT_CKPT:-}
        if [[ -z "$ON_POLICY_INIT_CKPT" ]]; then
            ON_POLICY_INIT_CKPT=$(find "$OUTPUT_ROOT/outputs" -path '*language/checkpoints/last.ckpt' \
                ! -path '*smoke*' -printf '%T@ %p\n' | sort -nr | head -1 | cut -d' ' -f2-)
        fi
        [[ -f "$ON_POLICY_INIT_CKPT" ]] || { echo "Set ON_POLICY_INIT_CKPT to a trained language checkpoint" >&2; exit 1; }
        export ON_POLICY_INIT_CKPT
        ;;
    teacher_forcing) ;;
    *) echo "Invalid LANGUAGE_TRAIN_MODE=$LANGUAGE_TRAIN_MODE" >&2; exit 1 ;;
esac

# Validate before extracting data or loading either model. CE-only runs must be
# explicitly requested, never inherited silently from an old shell environment.
"$STUDENT_ENV/bin/python" - "$LANGUAGE_KL_WEIGHT" "${ALLOW_CE_ONLY:-0}" "$LANGUAGE_TRAIN_MODE" <<'PY'
import math, sys
try:
    weight = float(sys.argv[1])
except ValueError:
    raise SystemExit("LANGUAGE_KL_WEIGHT must be a finite number")
if not math.isfinite(weight) or weight < 0:
    raise SystemExit("LANGUAGE_KL_WEIGHT must be finite and non-negative")
if weight == 0 and sys.argv[2] != "1":
    raise SystemExit("Refusing KL=0: set ALLOW_CE_ONLY=1 only for an intentional CE baseline")
if weight == 0 and sys.argv[3] == "on_policy":
    raise SystemExit("on-policy requires KL > 0 even when ALLOW_CE_ONLY=1")
PY
echo "Language implementation: $REPO_ROOT"
echo "Language training mode: $LANGUAGE_TRAIN_MODE"
echo "Language CE=$LANGUAGE_CE_WEIGHT KL=$LANGUAGE_KL_WEIGHT warmup=$LANGUAGE_KL_WARMUP_FRACTION"
if [[ "$LANGUAGE_TRAIN_MODE" == on_policy ]]; then
    echo "Initial language checkpoint: $ON_POLICY_INIT_CKPT"
    echo "Language logits cache: isolated per round under the new training output"
else
    echo "Language logits cache: $LANGUAGE_TEACHER_CACHE"
fi
[[ "${PREFLIGHT_ONLY:-0}" != 1 ]] || exit 0

if [[ "$LANGUAGE_TRAIN_MODE" == teacher_forcing && "${LANGUAGE_AUTO_REQUEUE:-0}" == 1 ]]; then
    trap 'phase_status=$?; if [[ "$phase_status" == 75 && -n "${SLURM_JOB_ID:-}" ]]; then scontrol requeue "$SLURM_JOB_ID"; fi' EXIT
fi

cd "$REPO_ROOT"
module load pytorch-conda/2.8
set +u
conda activate "$STUDENT_ENV"
set -u
source "$REPO_ROOT/env_project.sh"
LANGUAGE_PHASE_DEADLINE=0
if [[ "$LANGUAGE_TRAIN_MODE" == teacher_forcing && -n "${SLURM_JOB_ID:-}" ]]; then
    LANGUAGE_PHASE_DEADLINE=$("$STUDENT_ENV/bin/python" -c 'import os,time; now=int(time.time()); print(min(now+79200,int(os.environ.get("SLURM_JOB_END_TIME",now+86400))-600))')
fi

for required in "$VQA_ZIP" "$MANIFEST_DIR/train.jsonl" "$MANIFEST_DIR/val.jsonl" \
    "$TEACHER_CACHE/teacher_carrier_seeds.pt"; do
    [[ -e "$required" ]] || { echo "Missing required path: $required" >&2; exit 1; }
done

if [[ -z "${STAGE1_CKPT:-}" ]]; then
    STAGE1_CKPT=$(find "$OUTPUT_ROOT/outputs" -path '*/checkpoints/last.ckpt' \
        ! -path '*language*' -printf '%T@ %p\n' | sort -nr | head -1 | cut -d' ' -f2-)
fi
[[ -f "$STAGE1_CKPT" ]] || { echo "Missing Stage-1 checkpoint: $STAGE1_CKPT" >&2; exit 1; }

mkdir -p "$NUSCENES_ROOT" "$VQA_TMP_ROOT" "$OUTPUT_ROOT"
echo "Extracting language annotations to node-local storage: $VQA_TMP_ROOT"
unzip -q -o "$VQA_ZIP" 'data_nusc/desc/*' -d "$VQA_TMP_ROOT"

[[ -f "$TOKENIZER_PATH/tokenizer.model" ]] || {
    echo "Missing OmniDrive tokenizer: $TOKENIZER_PATH/tokenizer.model" >&2; exit 1;
}

echo "Extracting nuScenes sqfs files to node-local storage: $NUSCENES_ROOT"
extract_args=()
if [[ "${SMOKE_TEST:-0}" == 1 ]]; then
    extract_list="$NUSCENES_ROOT/smoke_extract_files.txt"
    "$STUDENT_ENV/bin/python" - "$MANIFEST_DIR" "$extract_list" "$SMOKE_SAMPLES" <<'PY'
import json, pathlib, sys
paths = set()
for split in ("train", "val"):
    selected = 0
    for line in (pathlib.Path(sys.argv[1]) / f"{split}.jsonl").open():
        record = json.loads(line)
        if all(record["future_mask"]):
            paths.update(camera["filename"] for camera in record["cameras"].values())
            selected += 1
            if selected == int(sys.argv[3]):
                break
pathlib.Path(sys.argv[2]).write_text("".join(f"{path}\n" for path in sorted(paths)))
PY
    extract_args=(-ef "$extract_list")
fi
for index in $(seq 1 "$NUSCENES_SQFS_COUNT"); do
    sqfs="$NUSCENES_SQFS_ROOT/p${index}.squashfs"
    [[ -f "$sqfs" ]] || { echo "Missing sqfs: $sqfs" >&2; exit 1; }
    unsquashfs -f -no-progress -d "$NUSCENES_ROOT" "${extract_args[@]}" "$sqfs"
done

export PYTHONPATH=${REPO_ROOT}:${PYTHONPATH:-}
export HF_HOME=${RUNTIME_ROOT}/model_assets/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
export OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=5
export NUSCENES_ROOT NUSCENES_MANIFEST_DIR=$MANIFEST_DIR
export OMNIDRIVE_TEACHER_CACHE=$TEACHER_CACHE
export OMNIDRIVE_VQA_ROOT=$VQA_TMP_ROOT
export NUSCENES_LANGUAGE_TOKENIZER=$TOKENIZER_PATH
export NUSCENES_STAGE1_CKPT=$STAGE1_CKPT
export NUSCENES_LANGUAGE_TEACHER_CACHE=$LANGUAGE_TEACHER_CACHE
export REPO_ROOT RUNTIME_ROOT OUTPUT_ROOT LANGUAGE_KL_WEIGHT LANGUAGE_CE_WEIGHT LANGUAGE_KL_WARMUP_FRACTION SMOKE_SAMPLES

if [[ "$LANGUAGE_TRAIN_MODE" == on_policy ]]; then
    [[ "$LANGUAGE_KL_WEIGHT" != 0 && "$LANGUAGE_KL_WEIGHT" != 0.0 ]] || { echo "on-policy requires KL > 0" >&2; exit 1; }
    if "$STUDENT_ENV/bin/python" -m simlingo_base_training.train_nuscenes_on_policy; then
        exit 0
    else
        policy_status=$?
        if [[ "$policy_status" == 75 && "${ON_POLICY_AUTO_REQUEUE:-0}" == 1 && -n "${SLURM_JOB_ID:-}" ]]; then
            echo "Requeueing job $SLURM_JOB_ID; completed on-policy phases will be reused"
            scontrol requeue "$SLURM_JOB_ID"
        else
            exit "$policy_status"
        fi
    fi
    exit 0
fi

if [[ "$LANGUAGE_KL_WEIGHT" != 0 && "$LANGUAGE_KL_WEIGHT" != 0.0 ]]; then
    TEACHER_PYTHON=${TEACHER_PYTHON:-${RUNTIME_ROOT}/conda_env/omnidrive/bin/python}
    OMNIDRIVE_REPO=${OMNIDRIVE_REPO:-/projects/bgpb/zhua/Depth-Alignment-AV/OmniDrive}
    TEACHER_CHECKPOINT=${TEACHER_CHECKPOINT:-${RUNTIME_ROOT}/model_assets/omnidrive/iter_10548.pth}
    cache_run() {
        local marker_dir
        marker_dir=$(mktemp -d "$VQA_TMP_ROOT/cache_phase.XXXXXX")
        env PYTHONNOUSERSITE=1 PYTHONPATH="$REPO_ROOT:$OMNIDRIVE_REPO" \
            "$STUDENT_ENV/bin/python" -m simlingo_base_training.run_language_phase \
            --deadline "$LANGUAGE_PHASE_DEADLINE" --completion-file "$marker_dir/completed.json" -- \
            "$TEACHER_PYTHON" -m simlingo_base_training.cache_omnidrive_language_logits \
            "${cache_args[@]}" "$@" --completion-file "$marker_dir/completed.json"
    }
    for split in train val; do
        cache_args=(
            --omnidrive-repo "$OMNIDRIVE_REPO" --checkpoint "$TEACHER_CHECKPOINT"
            --data-root "$NUSCENES_ROOT" --manifest "$MANIFEST_DIR/${split}.jsonl"
            --language-root "$VQA_TMP_ROOT" --tokenizer "$TOKENIZER_PATH"
            --output-dir "$LANGUAGE_TEACHER_CACHE" --device cuda:0 --topk "${TOPK:-64}"
        )
        [[ "${SMOKE_TEST:-0}" != 1 ]] || cache_args+=(--max-samples "$SMOKE_SAMPLES")
        echo "Checking ${split} language logits cache"
        if cache_run --check-only; then
            echo "${split} cache complete; reusing it"
        else
            cache_status=$?
            [[ "$cache_status" == 2 ]] || exit "$cache_status"
            echo "Generating missing/invalid ${split} language logits"
            cache_run
            cache_run --check-only
        fi
    done
fi

train_args=(experiment=nuscenes_language output_root="$OUTPUT_ROOT")
train_args+=(model.language_kl_weight="$LANGUAGE_KL_WEIGHT" model.language_ce_weight="$LANGUAGE_CE_WEIGHT")
train_args+=(model.language_kl_warmup_fraction="$LANGUAGE_KL_WARMUP_FRACTION")
if [[ "$LANGUAGE_KL_WEIGHT" != 0 && "$LANGUAGE_KL_WEIGHT" != 0.0 ]]; then
    [[ -d "$LANGUAGE_TEACHER_CACHE" ]] || {
        echo "LANGUAGE_TEACHER_CACHE is required when LANGUAGE_KL_WEIGHT is non-zero" >&2; exit 1;
    }
    train_args+=(data_module.language_teacher_cache_required=true)
fi
if [[ "${SMOKE_TEST:-0}" == 1 ]]; then
    train_args+=(max_epochs=1 data_module.batch_size=2 data_module.num_workers=0 data_module.max_samples="$SMOKE_SAMPLES" \
        limit_train_batches=1 limit_val_batches=1 enable_wandb=false \
        name=omnidrive_nuscenes_language_smoke)
fi
if [[ -n "${TRAIN_RUN_NAME:-}" ]]; then
    train_args+=(wandb_name="$TRAIN_RUN_NAME")
    run_name=omnidrive_nuscenes_language
    [[ "${SMOKE_TEST:-0}" != 1 ]] || run_name=omnidrive_nuscenes_language_smoke
    resume_ckpt="$OUTPUT_ROOT/outputs/${TRAIN_RUN_NAME}_${run_name}/checkpoints/last.ckpt"
    if [[ -f "$resume_ckpt" ]]; then
        train_args+=(resume=true resume_path="$resume_ckpt")
    fi
fi

echo "Stage-1 checkpoint: $STAGE1_CKPT"
"$STUDENT_ENV/bin/python" -m simlingo_base_training.run_language_phase \
    --deadline "$LANGUAGE_PHASE_DEADLINE" -- \
    "$STUDENT_ENV/bin/python" -m torch.distributed.run --standalone --nproc_per_node=1 \
    "$REPO_ROOT/simlingo_base_training/train_nuscenes_language.py" "${train_args[@]}"
