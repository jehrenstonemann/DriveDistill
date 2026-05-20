#!/bin/bash
#SBATCH --job-name=simlingo_train
#SBATCH --account=bgpb-delta-gpu       
#SBATCH --partition=gpuA100x4 
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16           
#SBATCH --gpus-per-node=1
#SBATCH --mem=32g                 
#SBATCH --time=24:00:00  


cd /u/zhua/simlingo
module load pytorch-conda/2.8
conda activate /u/zhua/simlingo/venv/


set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/u/zhua/simlingo}"
CKPT="/projects/bgpb/zhua/stu_ckpt/epoch=015.ckpt"
CARLA_ROOT="${CARLA_ROOT:-/projects/bgpb/zhua/software/carla0915}"
ROUTE_PATH="${ROUTE_PATH:-${REPO_ROOT}/leaderboard/data/bench2drive_split}"
OUT_ROOT="${OUT_ROOT:-${REPO_ROOT}/eval_results/bench2drive/simlingo_student/bench2drive/1}"
AGENT="${AGENT:-${REPO_ROOT}/team_code/agent_simlingo_student.py}"
SEED="${SEED:-1}"
PORT="${PORT:-2000}"
TM_PORT="${TM_PORT:-8000}"

if [[ ! -e "${CKPT}" ]]; then
  echo "找不到 checkpoint 路径: ${CKPT}" >&2
  exit 1
fi

if [[ ! -d "${ROUTE_PATH}" ]]; then
  echo "找不到路由目录: ${ROUTE_PATH}" >&2
  exit 1
fi

mkdir -p "${OUT_ROOT}/res" "${OUT_ROOT}/out" "${OUT_ROOT}/err" "${OUT_ROOT}/viz"

export CARLA_ROOT

export PYTHONPATH="${PYTHONPATH:-}"
export PYTHONPATH="${PYTHONPATH}:${CARLA_ROOT}/PythonAPI/carla"
export PYTHONPATH="${PYTHONPATH}:${CARLA_ROOT}/PythonAPI/carla/dist/carla-0.9.15-py3.7-linux-x86_64.egg"
export PYTHONPATH="${PYTHONPATH}:${REPO_ROOT}/Bench2Drive/leaderboard"
export PYTHONPATH="${PYTHONPATH}:${REPO_ROOT}/Bench2Drive/scenario_runner"
export SCENARIO_RUNNER_ROOT="${REPO_ROOT}/Bench2Drive/scenario_runner"

EVAL_PY="${REPO_ROOT}/Bench2Drive/leaderboard/leaderboard/leaderboard_evaluator.py"

route_id_from_xml() {
  local base fname suffix
  fname=$(basename "$1")
  base="${fname%.xml}"
  suffix="${base##*_}"
  printf '%03d' "$((10#${suffix}))"
}

mapfile -t _xmls < <(find "${ROUTE_PATH}" -maxdepth 1 -type f -name '*.xml' | LC_ALL=C sort)
if [[ ${#_xmls[@]} -eq 0 ]]; then
  echo "在 ${ROUTE_PATH} 下未发现 .xml 路由文件" >&2
  exit 1
fi

echo "REPO_ROOT=${REPO_ROOT}"
echo "CARLA_ROOT=${CARLA_ROOT}"
echo "ROUTE_PATH=${ROUTE_PATH} (${#_xmls[@]} routes)"
echo "OUT_ROOT=${OUT_ROOT}"
echo "CKPT=${CKPT}"
echo "AGENT=${AGENT}"
echo "SEED=${SEED} PORT=${PORT} TM_PORT=${TM_PORT}"
echo

failed_xmls=()
MAX_RETRIES=3

run_route() {
  local xml=$1 rid=$2 retry=$3
  local LOG="${OUT_ROOT}/out/${rid}_out.log"
  local ERR="${OUT_ROOT}/err/${rid}_err.log"
  export SAVE_PATH="${OUT_ROOT}/viz/${rid}"

  local tag=""
  if [[ "${retry}" -gt 0 ]]; then
    tag="(retry ${retry}/${MAX_RETRIES}) "
  fi

  echo "=== ${tag}route_id=${rid} ==="
  echo "    routes=${xml}"
  echo "    checkpoint(json)=${OUT_ROOT}/res/${rid}_res.json"

  pkill -9 -f "leaderboard_evaluator.*--port=${PORT}" 2>/dev/null || true
  pkill -9 -f "CarlaUE4.*-carla-rpc-port=${PORT}" 2>/dev/null || true
  sleep 3

  set +e
  timeout 3600 python3 -u "${EVAL_PY}" \
    --routes="${xml}" \
    --repetitions=1 \
    --track=SENSORS \
    --checkpoint="${OUT_ROOT}/res/${rid}_res.json" \
    --timeout=600 \
    --agent="${AGENT}" \
    --agent-config="${CKPT}" \
    --traffic-manager-seed="${SEED}" \
    --port="${PORT}" \
    --traffic-manager-port="${TM_PORT}" \
    > >(tee "${LOG}") 2> >(tee "${ERR}" >&2)
  local rc=$?
  set -e

  if [[ "${rc}" -eq 124 ]]; then
    echo "========== 超时 route_id=${rid} ==========" >&2
    return 1
  elif [[ "${rc}" -ne 0 ]]; then
    echo "========== CARLA 崩溃 route_id=${rid} (exit ${rc})，跳过 ==========" >&2
    return 1
  fi
  return 0
}

for xml in "${_xmls[@]}"; do
  rid="$(route_id_from_xml "${xml}")"
  mkdir -p "${OUT_ROOT}/viz/${rid}"

  RESULT_JSON="${OUT_ROOT}/res/${rid}_res.json"
  if [[ -f "${RESULT_JSON}" ]]; then
    _score=$(jq -r '._checkpoint.global_record.scores_mean.score_composed // empty' "${RESULT_JSON}" 2>/dev/null || true)
    if [[ -n "${_score}" && "${_score}" != "null" ]]; then
      echo "=== route_id=${rid} 已有分数 ${_score}，跳过 ==="
      continue
    fi
  fi

  if ! run_route "${xml}" "${rid}" 0; then
    failed_xmls+=("${xml}")
  fi
done

for ((retry=1; retry<=MAX_RETRIES && ${#failed_xmls[@]} > 0; retry++)); do
  echo "========== 重试第 ${retry}/${MAX_RETRIES} 轮，${#failed_xmls[@]} 个失败路由 =========="
  next_failed=()
  for xml in "${failed_xmls[@]}"; do
    rid="$(route_id_from_xml "${xml}")"
    if ! run_route "${xml}" "${rid}" "${retry}"; then
      next_failed+=("${xml}")
    fi
  done
  failed_xmls=("${next_failed[@]}")
done

if [[ ${#failed_xmls[@]} -gt 0 ]]; then
  echo "========== ${#failed_xmls[@]} 个路由最终失败 =========="
  for xml in "${failed_xmls[@]}"; do
    echo "  $(route_id_from_xml "${xml}"): ${xml}"
  done
fi

echo "全部完成。输出根目录: ${OUT_ROOT}"
