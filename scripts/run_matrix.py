"""CLI: 执行实验矩阵。

用法：python scripts/run_matrix.py --config configs/experiments.yaml \
      [--endpoint http://127.0.0.1:8321/v1/chat/completions] \
      [--repeats 3] [--output results/mock_matrix.jsonl]
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from inferbench.matrix import run_matrix  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="执行实验矩阵")
    parser.add_argument("--config", default="configs/experiments.yaml")
    parser.add_argument("--endpoint", default=None, help="覆盖 YAML 中的 endpoint")
    parser.add_argument("--repeats", type=int, default=None, help="覆盖 YAML 中的 repeats")
    parser.add_argument("--output", default=None, help="结果 JSONL 路径")
    parser.add_argument("--model", default=None, help="覆盖 YAML 中的 model 名")
    args = parser.parse_args()

    import yaml

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    endpoint = args.endpoint or cfg["endpoint"]
    repeats = args.repeats if args.repeats is not None else cfg.get("repeats", 1)
    output = args.output or cfg.get("output", "results/matrix.jsonl")

    records = run_matrix(args.config, endpoint, repeats, output, model=args.model)
    print(f"\n完成：{len(records)} 条记录已写入 {output}")


if __name__ == "__main__":
    main()
