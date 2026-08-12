#!/bin/bash

ROUTE_XML="${1:-/u/zhua/simlingo/leaderboard/data/bench2drive_split/bench2drive_77.xml}"
ROUTE_XML="$(realpath "$ROUTE_XML")"

cd /u/zhua/simlingo
module load pytorch-conda/2.8
conda activate /u/zhua/simlingo/venv/

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/u/zhua/simlingo}"
DATA_ROOT="${DATA_ROOT:-/work/hdd/bgpb/zhua/carlaout/teacher}"  # 所有输出数据的根目录
CKPT="${CKPT:-/u/zhua/simlingo/model/simlingo/checkpoints/epoch=013.ckpt/pytorch_model.pt}"
CARLA_ROOT="${CARLA_ROOT:-/projects/bgpb/zhua/software/carla0915}"
AGENT="${AGENT:-${REPO_ROOT}/team_code/agent_simlingo.py}"
SEED="${SEED:-1}"
PORT="${PORT:-2000}"
TM_PORT="${TM_PORT:-8000}"
ENABLE_RECORD="${ENABLE_RECORD:-1}"   # CARLA 录像 + event_log.json
ENABLE_DEBUG="${ENABLE_DEBUG:-1}"     # 每 5 帧保存 debug 图片

export SIMLINGO_DEBUG="${ENABLE_DEBUG}"

fname=$(basename "$ROUTE_XML")
base="${fname%.xml}"
suffix="${base##*_}"
RID=$(printf '%03d' "$((10#${suffix}))")

OUT_ROOT="${DATA_ROOT}/${RID}"

if [[ ! -e "${CKPT}" ]]; then
  echo "找不到 checkpoint 路径: ${CKPT}" >&2
  exit 1
fi

if [[ ! -f "${ROUTE_XML}" ]]; then
  echo "找不到路由文件: ${ROUTE_XML}" >&2
  exit 1
fi

mkdir -p "${OUT_ROOT}/res" "${OUT_ROOT}/out" "${OUT_ROOT}/err" "${OUT_ROOT}/viz/${RID}"

export CARLA_ROOT
export SAVE_PATH="${OUT_ROOT}/viz/${RID}"

export PYTHONPATH="${PYTHONPATH:-}"
export PYTHONPATH="${PYTHONPATH}:${CARLA_ROOT}/PythonAPI/carla"
export PYTHONPATH="${PYTHONPATH}:${CARLA_ROOT}/PythonAPI/carla/dist/carla-0.9.15-py3.7-linux-x86_64.egg"
export PYTHONPATH="${PYTHONPATH}:${REPO_ROOT}/Bench2Drive/leaderboard"
export PYTHONPATH="${PYTHONPATH}:${REPO_ROOT}/Bench2Drive/scenario_runner"
export SCENARIO_RUNNER_ROOT="${REPO_ROOT}/Bench2Drive/scenario_runner"

EVAL_PY="${REPO_ROOT}/Bench2Drive/leaderboard/leaderboard/leaderboard_evaluator.py"

echo "=========================================="
echo "Teacher Agent Eval"
echo "REPO_ROOT=${REPO_ROOT}"
echo "ROUTE_XML=${ROUTE_XML}"
echo "OUT_ROOT=${OUT_ROOT}"
echo "CKPT=${CKPT}"
echo "AGENT=${AGENT}"
echo "PORT=${PORT}  TM_PORT=${TM_PORT}"
echo "ENABLE_RECORD=${ENABLE_RECORD}"
echo "=========================================="

RECORD_FLAG=""
if [[ "${ENABLE_RECORD}" == "1" ]]; then
  RECORD_FLAG="--record=${OUT_ROOT}/viz/${RID}"
fi

pkill -9 -f "leaderboard_evaluator.*--port=${PORT}" 2>/dev/null || true
pkill -9 -f "CarlaUE4.*-carla-rpc-port=${PORT}" 2>/dev/null || true
sleep 3

echo "开始运行 route_id=${RID} ..."

timeout 3600 python3 -u "${EVAL_PY}" \
  --routes="${ROUTE_XML}" \
  --repetitions=1 \
  --track=SENSORS \
  --checkpoint="${OUT_ROOT}/res/${RID}_res.json" \
  --timeout=600 \
  --agent="${AGENT}" \
  --agent-config="${CKPT}" \
  --traffic-manager-seed="${SEED}" \
  --port="${PORT}" \
  --traffic-manager-port="${TM_PORT}" \
  ${RECORD_FLAG} \
  > >(tee "${OUT_ROOT}/out/${RID}_out.log") 2> >(tee "${OUT_ROOT}/err/${RID}_err.log" >&2)

RC=$?

if [[ "${RC}" -eq 124 ]]; then
  echo "========== 超时 route_id=${RID} ==========" >&2
elif [[ "${RC}" -ne 0 ]]; then
  echo "========== 异常退出 route_id=${RID} (exit ${RC}) ==========" >&2
else
  echo "========== 完成 route_id=${RID} =========="
fi

echo "输出根目录: ${OUT_ROOT}"
