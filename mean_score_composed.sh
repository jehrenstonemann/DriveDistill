#!/usr/bin/env bash
# 计算目录下所有 *.json 中 score_composed 的平均值（Bench2Drive/leaderboard 结果格式）。
# 用法: ./mean_score_composed.sh <目录>
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "用法: $0 <目录>" >&2
  exit 1
fi

dir=$1
if [[ ! -d "$dir" ]]; then
  echo "错误: 不是目录: $dir" >&2
  exit 1
fi

if ! command -v jq &>/dev/null; then
  echo "错误: 需要安装 jq" >&2
  exit 1
fi

# 与 leaderboard 结果一致：global_record.scores_mean.score_composed
jqpath='._checkpoint.global_record.scores_mean.score_composed'

mapfile -t files < <(find "$dir" -maxdepth 1 -type f -name '*.json' | sort)
if [[ ${#files[@]} -eq 0 ]]; then
  echo "错误: 目录内没有 .json 文件: $dir" >&2
  exit 1
fi

sum=0
n=0
for f in "${files[@]}"; do
  v=$(jq -r "$jqpath // empty" "$f")
  if [[ -z "$v" || "$v" == "null" ]]; then
    echo "警告: 跳过（无 score_composed）: $f" >&2
    continue
  fi
  sum=$(awk -v s="$sum" -v x="$v" 'BEGIN {printf "%.10f", s + x}')
  ((n++)) || true
done

if [[ "$n" -eq 0 ]]; then
  echo "错误: 没有可用的 score_composed" >&2
  exit 1
fi

mean=$(awk -v s="$sum" -v n="$n" 'BEGIN {printf "%.6f", s / n}')
echo "$mean"
echo "（共 $n 个 JSON 文件）" >&2
