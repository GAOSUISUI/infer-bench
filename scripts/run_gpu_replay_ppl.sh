#!/usr/bin/env bash
# GPU 机一键跑：ShareGPT 回放矩阵（72 条）+ WikiText-2 PPL 精度对比（fp16 vs awq）
#
# 用法（在 GPU 机仓库根目录 /root/inferbench 下）：
#   bash scripts/run_gpu_replay_ppl.sh
# 可选环境变量：
#   FP16_MODEL  / AWQ_MODEL / PORT  含义同 run_gpu_v2.sh
#   SKIP_REPLAY=1      跳过回放矩阵
#   SKIP_PPL=1         跳过 PPL 评测
#   PPL_MAX_WINDOWS=N  限制 PPL 窗口数（只做冒烟，默认全量）
#   HF_ENDPOINT        wiki/knowledge 下载镜像，默认 https://hf-mirror.com
set -uo pipefail

cd "$(dirname "$0")/.."

FP16_MODEL=${FP16_MODEL:-/root/autodl-tmp/qwen2.5-7b}
AWQ_MODEL=${AWQ_MODEL:-/root/autodl-tmp/qwen2.5-7b-awq}
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}

FAILED=()

# 1) ShareGPT 回放矩阵：6 配置 x 4 负载 x 3 repeats = 72 条
if [ "${SKIP_REPLAY:-0}" != "1" ]; then
  echo "==== [1/2] ShareGPT 回放矩阵 ===="
  CFG_DIR=configs/vllm_replay OUT_DIR=results/replay bash scripts/run_gpu_v2.sh || FAILED+=("replay")
fi

# 2) WikiText-2 PPL：同一语料，FP16 vs AWQ 各算一次
if [ "${SKIP_PPL:-0}" != "1" ]; then
  echo "==== [2/2] WikiText-2 PPL 精度对比 ===="
  mkdir -p results
  PPL_ARGS=()
  if [ -n "${PPL_MAX_WINDOWS:-}" ]; then
    PPL_ARGS+=(--max-windows "$PPL_MAX_WINDOWS")
  fi
  for pair in "fp16:${FP16_MODEL}" "awq:${AWQ_MODEL}"; do
    label=${pair%%:*}
    model=${pair#*:}
    echo "---- PPL $label ($model)"
    python -u scripts/eval_ppl.py \
      --model "$model" \
      --label "$label" \
      --output results/ppl.jsonl \
      "${PPL_ARGS[@]}" || FAILED+=("ppl_${label}")
  done
fi

echo "=============================================================="
if [ ${#FAILED[@]} -gt 0 ]; then
  echo "失败项: ${FAILED[*]}"
  exit 1
fi
echo "回放 + PPL 全部完成。结果: results/replay/、results/ppl.jsonl"
