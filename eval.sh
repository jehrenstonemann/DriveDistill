#!/bin/bash
#SBATCH -N 1
#SBATCH -p GPU-shared
#SBATCH -t 24:00:00
#SBATCH --gpus=v100-32:1
cd /ocean/projects/cis260009p/huaz/project/simlingo
module load cuda/12.4.0
module load anaconda3/2024.10-1
conda activate ./.venv


# 本地顺序评测：与 start_eval_simlingo.py 使用同一套 bench2drive_split XML、
# 同一套 route_id / res / viz 目录命名。
set -euo pipefail

# ---------- 模型 checkpoint（DeepSpeed 目录或含 pytorch_model.pt 的目录 / 单个 .pt）----------
CKPT="/ocean/projects/cis260098p/huaz/epoch=015.ckpt"

REPO_ROOT="${REPO_ROOT:-/ocean/projects/cis260009p/huaz/project/simlingo}"
# 可选：仅当要覆盖仓库内默认的 distill_custom_timm.yaml 时再设（例如某次 run 的 outputs/.../.hydra/config.yaml）
# export SIMLINGO_BASE_HYDRA_CONFIG="${REPO_ROOT}/outputs/xxx/.hydra/config.yaml"
CARLA_ROOT="${CARLA_ROOT:-${REPO_ROOT}/software/carla0915}"
ROUTE_PATH="${ROUTE_PATH:-${REPO_ROOT}/leaderboard/data/bench2drive_split}"
# 对应 Python 里 base_dir = join(out_root, agent, benchmark, seed)；默认对齐你之前的 shell
OUT_ROOT="${OUT_ROOT:-${REPO_ROOT}/eval_results/Bench2Drive/simlingo_base_custom/bench2drive/1}"
# distill student：默认 agent_simlingo_student.py；SIMLINGO_STUDENT_IMG=448 对**裁剪后**前视做 resize（对齐 image_ff_cropped）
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

# leaderboard_evaluator 需要进程环境里存在 CARLA_ROOT（仅 PYTHONPATH 不够）
export CARLA_ROOT

export PYTHONPATH="${PYTHONPATH:-}"
export PYTHONPATH="${PYTHONPATH}:${CARLA_ROOT}/PythonAPI/carla"
export PYTHONPATH="${PYTHONPATH}:${CARLA_ROOT}/PythonAPI/carla/dist/carla-0.9.15-py3.7-linux-x86_64.egg"
export PYTHONPATH="${PYTHONPATH}:${REPO_ROOT}/Bench2Drive/leaderboard"
export PYTHONPATH="${PYTHONPATH}:${REPO_ROOT}/Bench2Drive/scenario_runner"
export SCENARIO_RUNNER_ROOT="${REPO_ROOT}/Bench2Drive/scenario_runner"

EVAL_PY="${REPO_ROOT}/Bench2Drive/leaderboard/leaderboard/leaderboard_evaluator.py"

# 与 start_eval_simlingo.py 一致：bench2drive 用 zfill(3)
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
echo "Hydra: 未设置 SIMLINGO_BASE_HYDRA_CONFIG 时由 agent 使用仓库 distill_custom_timm.yaml"
[[ -n "${SIMLINGO_BASE_HYDRA_CONFIG:-}" ]] && echo "SIMLINGO_BASE_HYDRA_CONFIG=${SIMLINGO_BASE_HYDRA_CONFIG}"
echo "AGENT=${AGENT}"
echo "SEED=${SEED} PORT=${PORT} TM_PORT=${TM_PORT}"
echo

for xml in "${_xmls[@]}"; do
  rid="$(route_id_from_xml "${xml}")"
  SAVE_PATH="${OUT_ROOT}/viz/${rid}"
  RESULT_JSON="${OUT_ROOT}/res/${rid}_res.json"
  LOG="${OUT_ROOT}/out/${rid}_out.log"
  ERR="${OUT_ROOT}/err/${rid}_err.log"

  mkdir -p "${SAVE_PATH}"

  echo "=== route_id=${rid} ==="
  echo "    routes=${xml}"
  echo "    checkpoint(json)=${RESULT_JSON}"

  # 若 JSON 已存在且含有有效 score_composed，则跳过该 route
  if [[ -f "${RESULT_JSON}" ]]; then
    _score=$(jq -r '._checkpoint.global_record.scores_mean.score_composed // empty' "${RESULT_JSON}" 2>/dev/null || true)
    if [[ -n "${_score}" && "${_score}" != "null" ]]; then
      echo "    已有分数 score_composed=${_score}，跳过。"
      continue
    else
      echo "    JSON 存在但无有效分数，重新运行..."
    fi
  fi

  # 清理上一个 route 可能残留的进程（OOM/SIGKILL 时 atexit 不运行，导致显存泄漏）
  pkill -9 -f "leaderboard_evaluator.*--port=${PORT}" 2>/dev/null || true
  pkill -9 -f "CarlaUE4.*-carla-rpc-port=${PORT}" 2>/dev/null || true
  sleep 2

  export SAVE_PATH
  set +e
  # timeout 900: 给 Python 进程兜底（比 --timeout=600 多 5 分钟缓冲）。
  # 当 CARLA 崩溃后 Python 卡死时，强制杀掉进程使 tee 子进程随之退出，
  # 脚本可以继续处理后续 route，而不是永久阻塞。
  timeout 3600 python3 -u "${EVAL_PY}" \
    --routes="${xml}" \
    --repetitions=1 \
    --track=SENSORS \
    --checkpoint="${RESULT_JSON}" \
    --timeout=600 \
    --agent="${AGENT}" \
    --agent-config="${CKPT}" \
    --traffic-manager-seed="${SEED}" \
    --port="${PORT}" \
    --traffic-manager-port="${TM_PORT}" \
    > >(tee "${LOG}") 2> >(tee "${ERR}" >&2)
  rc=$?
  set -e
  if [[ "${rc}" -eq 124 ]]; then
    echo "========== 超时被强杀 (timeout 900s) route_id=${rid} ==========" >&2
    echo "完整日志: ${LOG}  ${ERR}" >&2
    echo "跳过此 route，继续下一个..." >&2
  elif [[ "${rc}" -ne 0 ]]; then
    echo "========== 失败 (exit ${rc}) route_id=${rid} ==========" >&2
    echo "完整日志: ${LOG}  ${ERR}" >&2
    exit "${rc}"
  fi
done

echo "全部完成。输出根目录: ${OUT_ROOT}"
