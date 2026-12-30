"""CLI: 汇总分析结果 JSONL -> 控制台表格 + CSV。

用法：python scripts/summarize.py results/matrix.jsonl [--csv results/summary.csv]
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from inferbench.storage import read_jsonl  # noqa: E402


def _load_mem_log(path: str) -> list[tuple[int, int]]:
    """读取 mem_logger JSONL，返回按 ts_ms 排序的 (ts_ms, mem_mb) 列表。"""
    return sorted((r["ts_ms"], r["mem_mb"]) for r in read_jsonl(path))


def _peak_mem(record: dict, samples: list[tuple[int, int]]) -> float | None:
    """取记录时间窗 [ts, ts + wall_time] 内的显存峰值（前后各放宽 2s 采样间隔）。"""
    ts = record.get("timestamp_ms")
    if ts is None:
        return None
    lo, hi = ts - 2000, ts + int(record.get("wall_time_s", 0) * 1000) + 2000
    window = [m for t, m in samples if lo <= t <= hi]
    return max(window) if window else None


def main() -> None:
    parser = argparse.ArgumentParser(description="汇总实验结果")
    parser.add_argument("jsonl", help="结果 JSONL 路径")
    parser.add_argument("--csv", default=None, help="输出 CSV 路径")
    parser.add_argument("--mem-log", default=None, help="mem_logger.py 产出的 JSONL，用于标注峰值显存")
    args = parser.parse_args()

    records = read_jsonl(args.jsonl)
    if not records:
        print("没有记录")
        return

    # 按 (engine_config, workload) 分组，跨重复取中位数
    groups: dict[tuple[str, str], list[dict]] = {}
    for r in records:
        groups.setdefault((r["engine_config"], r["workload"]), []).append(r)

    header = [
        "engine_config", "workload", "repeats",
        "ttft_ms_p50_med", "ttft_ms_p90_med", "tpot_ms_p50_med",
        "global_throughput_tok_s_med", "mem_peak_mb_med", "num_requests",
    ]
    mem_samples = _load_mem_log(args.mem_log) if args.mem_log else None
    rows = []
    for (engine, workload), rs in sorted(groups.items()):
        def med(key: str):
            vals = [r[key] for r in rs if r.get(key) is not None]
            return round(statistics.median(vals), 3) if vals else ""

        mem_col = ""
        if mem_samples is not None:
            peaks = [p for p in (_peak_mem(r, mem_samples) for r in rs) if p is not None]
            mem_col = round(statistics.median(peaks), 1) if peaks else ""

        rows.append([
            engine, workload, len(rs),
            med("ttft_ms_p50"), med("ttft_ms_p90"), med("tpot_ms_p50"),
            med("global_throughput_tok_s"),
            mem_col,
            rs[0]["num_requests"],
        ])

    widths = [max(len(header[i]), *(len(str(r[i])) for r in rows)) for i in range(len(header))]
    print("  ".join(h.ljust(w) for h, w in zip(header, widths)))
    for row in rows:
        print("  ".join(str(v).ljust(w) for v, w in zip(row, widths)))

    if args.csv:
        parent = os.path.dirname(args.csv)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)
        print(f"\nCSV 已写入 {args.csv}")


if __name__ == "__main__":
    main()
