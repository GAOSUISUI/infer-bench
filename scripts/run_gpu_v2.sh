#!/usr/bin/env bash
# GPU 机一键跑 v2 实验矩阵：6 个引擎配置依次启停 vLLM，自动采样显存
#
# 用法（在 GPU 机 /root/inferbench 下）：
#   bash scripts/run_gpu_v2.sh
# 可选环境变量：
#   FP16_MODEL   默认 /root/autodl-tmp/qwen2.5-7b
#   AWQ_MODEL    默认 /root/autodl-tmp/qwen2.5-7b-awq
#   PORT         默认 8000
#   SKIP_AWQ     设为 1 则只跑 FP16 三个配置
#   ONLY         逗号分隔的配置名过滤，如 ONLY=fp16_baseline,awq_baseline
#   CFG_DIR      配置目录，默认 configs/vllm_v2（回放可用 configs/vllm_replay）
#   OUT_DIR      显存日志与结果目录，默认 results/v2（回放可用 results/replay）
set -uo pipefail

cd "$(dirname "$0")/.."

FP16_MODEL=${FP16_MODEL:-/root/autodl-tmp/qwen2.5-7b}
AWQ_MODEL=${AWQ_MODEL:-/root/autodl-tmp/qwen2.5-7b-awq}
PORT=${PORT:-8000}
CFG_DIR=${CFG_DIR:-configs/vllm_v2}
OUT_DIR=${OUT_DIR:-results/v2}
SPEC_CFG='{"method": "ngram", "num_speculative_tokens": 3, "prompt_lookup_max": 5, "prompt_lookup_min": 2}'

mkdir -p "$OUT_DIR"

wait_ready() {
  local pid=$1
  for _ in $(seq 1 120); do
    local code
    code=$(curl -s -m 2 -o /dev/null -w "%{http_code}" "http://127.0.0.1:${PORT}/health" || true)
    if [ "$code" = "200" ]; then
      return 0
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "[error] vLLM 进程提前退出"
      return 1
    fi
    sleep 3
  done
  echo "[error] vLLM 6 分钟内未就绪"
  return 1
}

run_one() {
  local yaml=$1 served=$2 model_path=$3
  shift 3
  local tag
  tag=$(basename "$yaml" .yaml)

  if [ -n "${ONLY:-}" ] && [[ ",${ONLY}," != *",${tag},"* ]]; then
    echo "[skip] $tag"
    return 0
  fi

  local mem="$OUT_DIR/mem_${tag}.jsonl"
  local log="/root/vllm_${tag}.log"

  echo "=============================================================="
  echo "[$tag] 启动 vLLM: $model_path"
  vllm serve "$model_path" \
    --served-model-name "$served" \
    --port "$PORT" \
    --gpu-memory-utilization 0.90 \
    --max-model-len 8192 \
    --dtype float16 "$@" \
    > "$log" 2>&1 &
  local vpid=$!

  if ! wait_ready "$vpid"; then
    echo "[$tag] 启动失败，日志末尾："
    tail -20 "$log"
    kill "$vpid" 2>/dev/null || true
    return 1
  fi
  echo "[$tag] vLLM 就绪，开始矩阵"

  python scripts/mem_logger.py --output "$mem" &
  local mpid=$!
  python -u scripts/run_matrix.py \
    --config "$yaml" \
    --endpoint "http://127.0.0.1:${PORT}/v1/chat/completions"
  local rc=$?

  kill "$mpid" 2>/dev/null || true
  kill "$vpid" 2>/dev/null || true
  wait "$vpid" 2>/dev/null || true
  sleep 8
  echo "[$tag] 结束 rc=$rc，显存: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
  return $rc
}

FAILED=()

run_one "$CFG_DIR/fp16_baseline.yaml" Qwen/Qwen2.5-7B-Instruct "$FP16_MODEL" || FAILED+=("fp16_baseline")
run_one "$CFG_DIR/fp16_prefix_cache.yaml" Qwen/Qwen2.5-7B-Instruct "$FP16_MODEL" \
  --enable-prefix-caching || FAILED+=("fp16_prefix_cache")

run_one "$CFG_DIR/fp16_spec_decode.yaml" Qwen/Qwen2.5-7B-Instruct "$FP16_MODEL" \
  --speculative-config "$SPEC_CFG" || FAILED+=("fp16_spec_decode")

if [ "${SKIP_AWQ:-0}" != "1" ]; then
  run_one "$CFG_DIR/awq_baseline.yaml" Qwen/Qwen2.5-7B-Instruct-AWQ "$AWQ_MODEL" || FAILED+=("awq_baseline")
  run_one "$CFG_DIR/awq_prefix_cache.yaml" Qwen/Qwen2.5-7B-Instruct-AWQ "$AWQ_MODEL" \
    --enable-prefix-caching || FAILED+=("awq_prefix_cache")
  run_one "$CFG_DIR/awq_spec_decode.yaml" Qwen/Qwen2.5-7B-Instruct-AWQ "$AWQ_MODEL" \
    --speculative-config "$SPEC_CFG" || FAILED+=("awq_spec_decode")
fi

echo "=============================================================="
if [ ${#FAILED[@]} -gt 0 ]; then
  echo "失败配置: ${FAILED[*]}"
  exit 1
fi
echo "全部配置完成。结果在 ${OUT_DIR}/ 下"
