"""CLI: 推荐器留出验证。

用法：python scripts/train_recommender.py --data results/mock_matrix_v1.jsonl \
      [--objective ttft_ms_p50] [--maximize]
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from recommender.dataset import load_samples  # noqa: E402
from recommender.validate import format_report, leave_one_workload_out  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="推荐器留出验证")
    parser.add_argument("--data", nargs="+", required=True, help="实验 JSONL 路径（可多份）")
    parser.add_argument("--objective", default="ttft_ms_p50")
    parser.add_argument("--maximize", action="store_true", help="目标改为最大化（如吞吐）")
    args = parser.parse_args()

    samples = load_samples(args.data)
    print(f"样本数: {len(samples)}（{len({s['workload'] for s in samples})} 种负载 x {len({s['config'] for s in samples})} 种配置）")

    rows, summary = leave_one_workload_out(samples, args.objective, minimize=None if not args.maximize else False)
    print(format_report(rows, summary))


if __name__ == "__main__":
    main()
