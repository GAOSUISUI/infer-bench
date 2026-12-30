"""CLI: 从 ShareGPT / LMSYS-Chat-1M 抽样，生成可回放的请求文件。

用法：
  python scripts/prepare_replay.py --input raw_sharegpt.json --num 200 \
      --output data/replay_sharegpt.jsonl [--multi-turn] [--output-tokens 64 256]
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from inferbench.replay import build_replay_requests, save_requests  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="从真实对话数据集抽样生成回放请求")
    parser.add_argument("--input", required=True, help="原始数据集路径（ShareGPT .json 或 LMSYS .jsonl）")
    parser.add_argument("--num", type=int, default=200, help="抽样的对话数")
    parser.add_argument("--output", default="data/replay_requests.jsonl")
    parser.add_argument("--output-tokens", nargs=2, type=int, default=[64, 256],
                        metavar=("MIN", "MAX"), help="输出长度采样范围")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--multi-turn", action="store_true", help="拼接全部轮次为单个 prompt")
    parser.add_argument("--max-input-tokens", type=int, default=3000,
                        help="估计输入 token（词数）上限，过滤超长对话；<=0 表示不过滤")
    args = parser.parse_args()

    max_in = args.max_input_tokens if args.max_input_tokens and args.max_input_tokens > 0 else None
    requests = build_replay_requests(
        args.input,
        num_requests=args.num,
        output_tokens=tuple(args.output_tokens),
        seed=args.seed,
        multi_turn=args.multi_turn,
        max_input_tokens=max_in,
    )
    save_requests(requests, args.output)
    ins = [r.input_tokens for r in requests]
    print(f"已生成 {len(requests)} 条回放请求 -> {args.output}")
    print(f"输入 token（估计）min/mean/max = {min(ins)} / {sum(ins)/len(ins):.0f} / {max(ins)}")


if __name__ == "__main__":
    main()
