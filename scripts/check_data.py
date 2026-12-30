"""数据集质量检查（M2 验收门槛：数据集 >=500 条且质量检查通过）。

用法：python scripts/check_data.py results/matrix.jsonl [--min-records 500] [--cv-warn 0.15]
检查项：
1. 必填字段齐全、数值合理（ttft>0、输出 token>0、wall_time>0）
2. 负载特征向量完整
3. 分组重复数一致（每组 repeats 相同）
4. 组内重复变异性：ttft_p50 变异系数 CV 超阈值则告警（数据噪声，计划书 5 节风险）
   注：repeats>=3 时剔除 repeat_idx=0（首跑为冷启动，含引擎编译/CUDA graph 捕获伪影），
   对稳态重复计算变异系数
"""

from __future__ import annotations

import argparse
import statistics
import sys
import os
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from inferbench.storage import read_jsonl  # noqa: E402

REQUIRED_FIELDS = [
    "schema_version", "timestamp", "repeat_idx", "workload_features",
    "engine_config", "workload", "num_requests",
    "ttft_ms_p50", "ttft_ms_p90", "tpot_ms_p50",
    "global_throughput_tok_s", "total_output_tokens", "wall_time_s",
]
REQUIRED_FEATURES = [
    "num_requests", "concurrency", "input_tokens_mean",
    "output_tokens_mean", "shared_prefix_ratio",
]


def cv(values: list[float]) -> float:
    mean = statistics.mean(values)
    if mean == 0:
        return 0.0
    return statistics.pstdev(values) / mean


def main() -> int:
    parser = argparse.ArgumentParser(description="数据集质量检查")
    parser.add_argument("jsonl")
    parser.add_argument("--min-records", type=int, default=500)
    parser.add_argument("--cv-warn", type=float, default=0.15)
    args = parser.parse_args()

    records = read_jsonl(args.jsonl)
    errors: list[str] = []
    warns: list[str] = []

    if not records:
        print("FAIL: 没有记录")
        return 1
    if len(records) < args.min_records:
        warns.append(f"记录数 {len(records)} < 目标 {args.min_records}")

    missing = [r for r in records if any(k not in r for k in REQUIRED_FIELDS)]
    if missing:
        errors.append(f"{len(missing)} 条记录缺少必填字段，示例: {missing[0].get('engine_config')}/{missing[0].get('workload')}")

    bad_numeric = [
        r for r in records
        if r.get("ttft_ms_p50", 0) <= 0
        or r.get("total_output_tokens", 0) <= 0
        or r.get("wall_time_s", 0) <= 0
        or r.get("global_throughput_tok_s", 0) <= 0
    ]
    if bad_numeric:
        errors.append(f"{len(bad_numeric)} 条记录数值不合法（ttft/token/wall/吞吐 <= 0）")

    missing_feat = [
        r for r in records if any(k not in (r.get("workload_features") or {}) for k in REQUIRED_FEATURES)
    ]
    if missing_feat:
        errors.append(f"{len(missing_feat)} 条记录缺少负载特征向量")

    group_lists: dict[tuple[str, str], list[dict]] = {}
    for r in records:
        group_lists.setdefault((r["engine_config"], r["workload"]), []).append(r)
    groups = Counter({k: len(v) for k, v in group_lists.items()})
    repeat_counts = set(groups.values())
    if len(repeat_counts) > 1:
        warns.append(f"各组重复数不一致: {sorted(repeat_counts)}")

    noisy = []
    for (engine, workload), rs in group_lists.items():
        steady = sorted(rs, key=lambda r: r.get("repeat_idx", 0))
        if len(steady) >= 3:
            steady = [r for r in steady if r.get("repeat_idx", 0) != 0]
        vals = [r["ttft_ms_p50"] for r in steady]
        if len(vals) >= 2:
            c = cv(vals)
            if c > args.cv_warn:
                noisy.append(f"{engine}/{workload} CV={c:.3f}")
    if noisy:
        warns.append(f"组内重复变异过大（CV>{args.cv_warn}）: {'; '.join(noisy)}")

    print(f"记录总数: {len(records)}，分组数: {len(groups)}")
    for w in warns:
        print(f"WARN: {w}")
    for e in errors:
        print(f"FAIL: {e}")
    if errors:
        print("\n质量检查: FAIL")
        return 1
    print("\n质量检查: PASS" + ("（带告警）" if warns else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
