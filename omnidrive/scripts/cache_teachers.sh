#!/usr/bin/env bash
# Run frozen teacher caching in the upstream OmniDrive environment.
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mode="${1:?Usage: cache_teachers.sh driving|language [additional cache options]}"
shift
: "${TEACHER_PYTHON:?Set TEACHER_PYTHON to the upstream OmniDrive interpreter}"
: "${OMNIDRIVE_REPO:?Set OMNIDRIVE_REPO}"
: "${TEACHER_CHECKPOINT:?Set TEACHER_CHECKPOINT}"
: "${NUSCENES_ROOT:?Set NUSCENES_ROOT}"
: "${NUSCENES_MANIFEST_DIR:?Set NUSCENES_MANIFEST_DIR}"
export PYTHONPATH="${repo_root}:${OMNIDRIVE_REPO}:${PYTHONPATH:-}"
cd "${repo_root}"
for split in train val; do
    if [[ "${mode}" == driving ]]; then
        : "${OMNIDRIVE_TEACHER_CACHE:?Set OMNIDRIVE_TEACHER_CACHE}"
        "${TEACHER_PYTHON}" -m simlingo_base_training.cache_omnidrive_teacher \
            --omnidrive-repo "${OMNIDRIVE_REPO}" --checkpoint "${TEACHER_CHECKPOINT}" \
            --data-root "${NUSCENES_ROOT}" --manifest-dir "${NUSCENES_MANIFEST_DIR}" \
            --split "${split}" --output-dir "${OMNIDRIVE_TEACHER_CACHE}" \
            --cache-vision --batch-size 1 "$@"
    elif [[ "${mode}" == language ]]; then
        : "${OMNIDRIVE_VQA_ROOT:?Set OMNIDRIVE_VQA_ROOT}"
        : "${NUSCENES_LANGUAGE_TOKENIZER:?Set NUSCENES_LANGUAGE_TOKENIZER}"
        : "${NUSCENES_LANGUAGE_TEACHER_CACHE:?Set NUSCENES_LANGUAGE_TEACHER_CACHE}"
        "${TEACHER_PYTHON}" -m simlingo_base_training.cache_omnidrive_language_logits \
            --omnidrive-repo "${OMNIDRIVE_REPO}" --checkpoint "${TEACHER_CHECKPOINT}" \
            --data-root "${NUSCENES_ROOT}" --manifest "${NUSCENES_MANIFEST_DIR}/${split}.jsonl" \
            --language-root "${OMNIDRIVE_VQA_ROOT}" --tokenizer "${NUSCENES_LANGUAGE_TOKENIZER}" \
            --output-dir "${NUSCENES_LANGUAGE_TEACHER_CACHE}" --topk 64 "$@"
    else
        echo "Expected driving or language, got: ${mode}" >&2
        exit 2
    fi
done
