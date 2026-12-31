#!/usr/bin/env bash
# GPU 单次开机全流程：环境自检 -> 参数扫描（12 配置 x 12 负载 x 3 repeats = 432 条）
#                     -> 自动分析（相对 baseline 变化 + 逐负载最优） -> 结果打包
#
# 用法（GPU 机 /root/inferbench 下，先 git pull 拿到最新配置）：
#   bash scripts/run_gpu_all.sh
# 可选环境变量：
#   FP16_MODEL / AWQ_MODEL / PORT / ONLY / SKIP_FP16   透传给 run_gpu_sweep.sh
#   SKIP_ANALYZE=1   跳过自动分析
# 说明：
#   - 不自动关机，全部结束后打印结果包路径，回传后手动关机即可
#   - 中途中断可用 ONLY=剩余tag 续跑（run_gpu_sweep.sh 会先清掉该 tag 旧结果再重跑）
set -uo pipefail

cd "$(dirname "$0")/.."

FP16_MODEL=${FP16_MODEL:-/root/autodl-tmp/qwen2.5-7b}
AWQ_MODEL=${AWQ_MODEL:-/root/autodl-tmp/qwen2.5-7b-awq}
OUT_DIR=${OUT_DIR:-results/sweep}

echo "== [1/4] 环境自检 =="
command -v python >/dev/null || { echo "[error] 缺 python（先 export PATH=/root/miniconda3/bin:\$PATH）"; exit 1; }
command -v vllm >/dev/null || { echo "[error] 缺 vllm，先 pip install -r requirements-gpu.txt"; exit 1; }

for d in "$FP16_MODEL" "$AWQ_MODEL"; do
  if [ ! -d "$d" ]; then
    echo "[error] 模型目录不存在：$d"
    exit 1
  elif [ ! -f "$d/config.json" ]; then
    echo "[error] 模型目录不完整：$d（缺 config.json）"
    exit 1
  fi
done
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
python -c "import vllm, transformers; print('vllm', vllm.__version__, 'transformers', transformers.__version__); assert transformers.__version__.startswith('4.'), '必须钉 transformers 4.x'"
echo "磁盘余量: $(df -h . | awk 'NR==2 {print $4}')"
if pgrep -af "vllm serve" >/dev/null 2>&1; then
  echo "[warn] 检测到残留 vllm serve 进程："
  pgrep -af "vllm serve" || true
  echo "请先确认端口 ${PORT:-8000} 无占用，必要时 pkill -f 'vllm serve'"
else
  echo "无残留 vllm serve 进程"
fi

echo "== [2/4] 参数扫描（12 配置，预计 3.5~4 小时；SKIP_FP16=1 约 2.5 小时）=="
bash scripts/run_gpu_sweep.sh
rc=$?

echo "== [3/4] 自动分析 =="
if ls "$OUT_DIR"/*.jsonl >/dev/null 2>&1 && [ "${SKIP_ANALYZE:-0}" != "1" ]; then
  python scripts/analyze_sweep.py --dir "$OUT_DIR" --baseline awq-baseline \
    --csv "$OUT_DIR/summary_sweep.csv" 2>&1 | tee "$OUT_DIR/analysis_sweep.txt"
else
  echo "无结果文件或已跳过分析"
fi

echo "== [4/4] 结果打包 =="
if [ -d "$OUT_DIR" ]; then
  tar -czf results/sweep_bundle.tar.gz "$OUT_DIR"
  ls -lh results/sweep_bundle.tar.gz
  echo "结果包：results/sweep_bundle.tar.gz（回传后手动关机）"
fi

if [ "$rc" -ne 0 ]; then
  echo "注意：有配置失败（见上方 失败配置 列表），可用 ONLY=... 单独续跑"
fi
exit "$rc"
