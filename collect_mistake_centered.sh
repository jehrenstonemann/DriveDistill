#!/bin/bash
set -euo pipefail

REPO_ROOT="/u/xhuang10/code/simlingo"
ROUTE_SOURCE="${REPO_ROOT}/leaderboard/data/bench2drive220.xml"
COLLECTION_ROUTES="${REPO_ROOT}/data/on_policy_routes/mistake_centered_collection"
RESULT_ROOT="${REPO_ROOT}/eval_results/mistake_centered_collection"
MISTAKE_DATA_ROOT="/projects/bgpb/xhuang10/simlingo_mistake_centered/data"
STUDENT_CKPT="/projects/bgpb/checkpoints/epoch=015.ckpt"
MAX_PARALLEL_JOBS="${MAX_PARALLEL_JOBS:-8}"

SCENARIO_TYPES=(
    ConstructionObstacle
    ConstructionObstacleTwoWays
    ParkedObstacle
    ParkedObstacleTwoWays
    DynamicObjectCrossing
    PedestrianCrossing
    HighwayExit
    BlockedIntersection
    SignalizedJunctionLeftTurn
    InterurbanAdvancedActorFlow
)
HELD_OUT_IDS=(2390 2509 3099 3564 4683 23658 23687 24078 24333 24784 25318 27494)

cd "${REPO_ROOT}"
test -f "${ROUTE_SOURCE}"
test -d "${STUDENT_CKPT}"
mkdir -p "${MISTAKE_DATA_ROOT}" "${RESULT_ROOT}"

if [[ ! -e "${COLLECTION_ROUTES}" ]]; then
    /u/xhuang10/.conda/envs/simlingo/bin/python tools/select_on_policy_routes.py \
        --input "${ROUTE_SOURCE}" \
        --output-dir "${COLLECTION_ROUTES}" \
        --scenario-types "${SCENARIO_TYPES[@]}" \
        --per-scenario 3 \
        --seed 2027 \
        --exclude-ids "${HELD_OUT_IDS[@]}"
fi

route_count=$(find "${COLLECTION_ROUTES}" -maxdepth 1 -name '*.xml' | wc -l)
if [[ "${route_count}" -ne 30 ]]; then
    echo "Expected 30 balanced routes, found ${route_count}." >&2
    exit 1
fi

/u/xhuang10/.conda/envs/simlingo/bin/python -u start_eval.py \
    --mode student \
    --out-root "${RESULT_ROOT}" \
    --route-path "${COLLECTION_ROUTES}" \
    --checkpoint "${STUDENT_CKPT}" \
    --partition gpuA100x4 \
    --account bgpb-delta-gpu \
    --slurm-time 02:00:00 \
    --slurm-mem 40gb \
    --max-parallel-jobs "${MAX_PARALLEL_JOBS}" \
    --tries 3 \
    --seeds 1 2 \
    --on-policy-data-root "${MISTAKE_DATA_ROOT}" \
    --on-policy-run-id baseline_epoch_015 \
    --on-policy-priority-scale 0.0 \
    --on-policy-recovery-horizon 10 \
    --student-hydra-config "${REPO_ROOT}/simlingo_base_training/config/experiment/distill_custom_timm.yaml"
