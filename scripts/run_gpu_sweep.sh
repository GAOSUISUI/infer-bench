#!/usr/bin/env bash
# GPU 机一键跑性能参数扫描：固定模型权重，扫描 vLLM 0.8.5（V1 引擎）调度参数
#
# 用法（在 GPU 机 /root/inferbench 下）：
#   bash scripts/run_gpu_sweep.sh
# 可选环境变量：
#   FP16_MODEL   默认 /root/autodl-tmp/qwen2.5-7b
#   AWQ_MODEL    默认 /root/autodl-tmp/qwen2.5-7b-awq
#   PORT         默认 8000
#   SKIP_FP16    设为 1 则跳过 3 个 FP16 对照配置（只跑 AWQ 9 组）
#   ONLY         逗号分隔的配置 tag 过滤，如 ONLY=awq_baseline,awq_mbt4096
#   CFG_DIR      配置目录，默认 configs/vllm_sweep
#   OUT_DIR      显存日志与结果目录，默认 results/sweep
#
# 扫描矩阵（12 配置 x 12 负载 x 3 repeats = 432 条，执行顺序 AWQ 优先）：
#   AWQ 参数扫描 : baseline / mbt512 / mbt1024 / mbt4096 / mbt8192 / gpu95 / no_prefix_cache
#   AWQ 引擎诊断 : v0_baseline（VLLM_USE_V1=0）/ spec_v1（VLLM_USE_V1=1 + ngram）
#   FP16 对照    : baseline / mbt1024 / mbt4096
# 说明：vLLM 0.8.5 默认走 V1 引擎，chunked prefill 恒开且无法关闭，因此不设
#       --enable-chunked-prefill 开关，改扫 --max-num-batched-tokens；
#       V1 下 24GB 卡 serving 默认 mbt=2048 / mns=256，且 prefix caching 默认开。
set -uo pipefail

cd "$(dirname "$0")/.."

FP16_MODEL=${FP16_MODEL:-/root/autodl-tmp/qwen2.5-7b}
AWQ_MODEL=${AWQ_MODEL:-/root/autodl-tmp/qwen2.5-7b-awq}
PORT=${PORT:-8000}
CFG_DIR=${CFG_DIR:-configs/vllm_sweep}
OUT_DIR=${OUT_DIR:-results/sweep}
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
  local log="/root/vllm_sweep_${tag}.log"
  # 每个 tag 重跑前清掉旧结果，避免重复记录污染中位数
  rm -f "$mem" "$OUT_DIR/${tag}.jsonl"

  echo "=============================================================="
  echo "[$tag] 启动 vLLM: $model_path ${VLLM_ENV:-} $*"
  env ${VLLM_ENV:-} vllm serve "$model_path" \
    --served-model-name "$served" \
    --port "$PORT" \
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

# ---- 1) AWQ 参数扫描（核心，优先跑） ----
run_one "$CFG_DIR/awq_baseline.yaml" Qwen/Qwen2.5-7B-Instruct-AWQ "$AWQ_MODEL" \
  --gpu-memory-utilization 0.90 || FAILED+=("awq_baseline")
run_one "$CFG_DIR/awq_mbt512.yaml" Qwen/Qwen2.5-7B-Instruct-AWQ "$AWQ_MODEL" \
  --gpu-memory-utilization 0.90 --max-num-batched-tokens 512 || FAILED+=("awq_mbt512")
run_one "$CFG_DIR/awq_mbt1024.yaml" Qwen/Qwen2.5-7B-Instruct-AWQ "$AWQ_MODEL" \
  --gpu-memory-utilization 0.90 --max-num-batched-tokens 1024 || FAILED+=("awq_mbt1024")
run_one "$CFG_DIR/awq_mbt4096.yaml" Qwen/Qwen2.5-7B-Instruct-AWQ "$AWQ_MODEL" \
  --gpu-memory-utilization 0.90 --max-num-batched-tokens 4096 || FAILED+=("awq_mbt4096")
run_one "$CFG_DIR/awq_mbt8192.yaml" Qwen/Qwen2.5-7B-Instruct-AWQ "$AWQ_MODEL" \
  --gpu-memory-utilization 0.90 --max-num-batched-tokens 8192 || FAILED+=("awq_mbt8192")
run_one "$CFG_DIR/awq_gpu95.yaml" Qwen/Qwen2.5-7B-Instruct-AWQ "$AWQ_MODEL" \
  --gpu-memory-utilization 0.95 || FAILED+=("awq_gpu95")
run_one "$CFG_DIR/awq_no_prefix_cache.yaml" Qwen/Qwen2.5-7B-Instruct-AWQ "$AWQ_MODEL" \
  --gpu-memory-utilization 0.90 --no-enable-prefix-caching || FAILED+=("awq_no_prefix_cache")

# ---- 2) AWQ 引擎诊断（校正 v2 中 V0/V1 混杂） ----
VLLM_ENV="VLLM_USE_V1=0" run_one "$CFG_DIR/awq_v0_baseline.yaml" Qwen/Qwen2.5-7B-Instruct-AWQ "$AWQ_MODEL" \
  --gpu-memory-utilization 0.90 || FAILED+=("awq_v0_baseline")
VLLM_ENV="VLLM_USE_V1=1" run_one "$CFG_DIR/awq_spec_v1.yaml" Qwen/Qwen2.5-7B-Instruct-AWQ "$AWQ_MODEL" \
  --gpu-memory-utilization 0.90 --speculative-config "$SPEC_CFG" || FAILED+=("awq_spec_v1")

# ---- 3) FP16 对照 ----
if [ "${SKIP_FP16:-0}" != "1" ]; then
  run_one "$CFG_DIR/fp16_baseline.yaml" Qwen/Qwen2.5-7B-Instruct "$FP16_MODEL" \
    --gpu-memory-utilization 0.90 || FAILED+=("fp16_baseline")
  run_one "$CFG_DIR/fp16_mbt1024.yaml" Qwen/Qwen2.5-7B-Instruct "$FP16_MODEL" \
    --gpu-memory-utilization 0.90 --max-num-batched-tokens 1024 || FAILED+=("fp16_mbt1024")
  run_one "$CFG_DIR/fp16_mbt4096.yaml" Qwen/Qwen2.5-7B-Instruct "$FP16_MODEL" \
    --gpu-memory-utilization 0.90 --max-num-batched-tokens 4096 || FAILED+=("fp16_mbt4096")
fi

echo "=============================================================="
if [ ${#FAILED[@]} -gt 0 ]; then
  echo "失败配置: ${FAILED[*]}"
  exit 1
fi
echo "全部配置完成。结果在 ${OUT_DIR}/ 下"
