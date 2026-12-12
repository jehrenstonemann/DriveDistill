#!/usr/bin/env bash
# Sequential evaluation; the bundled evaluator owns and stops its CARLA server.
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${CARLA_ROOT:?Set CARLA_ROOT to the CARLA 0.9.15 installation}"
: "${SIMLINGO_STUDENT_CKPT:?Set SIMLINGO_STUDENT_CKPT to the checkpoint}"
route_path="${ROUTE_PATH:-${repo_root}/Bench2Drive/leaderboard/data/bench2drive_split}"
out_root="${OUT_ROOT:-${repo_root}/eval_results/student}"
python_bin="${SIMLINGO_PYTHON:-python}"
export CARLA_ROOT
export PYTHONPATH="${repo_root}:${repo_root}/team_code:${repo_root}/Bench2Drive/leaderboard:${repo_root}/Bench2Drive/scenario_runner:${CARLA_ROOT}/PythonAPI/carla:${PYTHONPATH:-}"
export SCENARIO_RUNNER_ROOT="${repo_root}/Bench2Drive/scenario_runner"
export SIMLINGO_DEBUG="${SIMLINGO_DEBUG:-0}"
test -e "${SIMLINGO_STUDENT_CKPT}"
test -x "${CARLA_ROOT}/CarlaUE4.sh"
shopt -s nullglob
routes=("${route_path}"/*.xml)
if (( ${#routes[@]} == 0 )); then
    echo "No route XML files under ${route_path}" >&2
    exit 2
fi
mkdir -p "${out_root}/res" "${out_root}/logs" "${out_root}/viz"
cd "${repo_root}"
for route in "${routes[@]}"; do
    route_id="$(basename "${route}" .xml)"
    export ROUTES="${route}"
    export SAVE_PATH="${out_root}/viz/${route_id}"
    "${python_bin}" -u Bench2Drive/leaderboard/leaderboard/leaderboard_evaluator.py \
        --routes="${route}" --repetitions=1 --track=SENSORS \
        --checkpoint="${out_root}/res/${route_id}.json" --timeout=600 \
        --agent="${repo_root}/team_code/agent_simlingo_student.py" \
        --agent-config="${SIMLINGO_STUDENT_CKPT}" \
        --traffic-manager-seed="${SEED:-42}" --port="${PORT:-2000}" \
        --traffic-manager-port="${TM_PORT:-8000}" --gpu-rank="${GPU_RANK:-0}" \
        "$@" > "${out_root}/logs/${route_id}.log" 2>&1
done
