"""GPU 显存采样器（GPU 机上运行，与 run_matrix 同步开启）。

用法：python scripts/mem_logger.py [--interval 1.0] [--duration 600] [--output results/mem.jsonl]
- 每隔 interval 秒调用 nvidia-smi 采样已用显存（MiB）
- duration 不给则一直采样到 Ctrl+C
- 输出 JSONL: {"ts_ms": ..., "mem_mb": ...}
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from inferbench.storage import append_jsonl  # noqa: E402


def sample_mem_mb() -> int | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        first_line = out.stdout.strip().splitlines()[0]
        return int(float(first_line))
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description="GPU 显存采样")
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--duration", type=float, default=None, help="采样秒数，缺省直到 Ctrl+C")
    parser.add_argument("--output", default="results/mem.jsonl")
    args = parser.parse_args()

    if sample_mem_mb() is None:
        print("错误：nvidia-smi 不可用，请确认 GPU 机上运行")
        return 1

    print(f"开始采样 -> {args.output} (interval={args.interval}s)")
    start = time.time()
    try:
        while True:
            mem_mb = sample_mem_mb()
            if mem_mb is not None:
                append_jsonl(args.output, {"ts_ms": time.time_ns() // 1_000_000, "mem_mb": mem_mb})
            if args.duration is not None and time.time() - start >= args.duration:
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass
    print("采样结束")
    return 0


if __name__ == "__main__":
    sys.exit(main())
