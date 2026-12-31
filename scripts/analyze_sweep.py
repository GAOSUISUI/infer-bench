"""CLI: 分析性能参数扫描结果（results/sweep/*.jsonl）。

按 (config, workload) 取稳态中位数（复用 recommender.dataset.load_samples，
repeats>=3 时已剔除 repeat_idx=0），以 baseline 为参照输出各配置的相对变化，
并列出每个负载下吞吐 / TTFT 的最优配置。

用法：
  python scripts/analyze_sweep.py --dir results/sweep
  python scripts/analyze_sweep.py --dir results/sweep --baseline awq-baseline \
      --csv results/sweep/summary_sweep.csv
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from recommender.dataset import load_samples  # noqa: E402


def _pct(new: float | None, ref: float | None) -> str:
    if new is None or ref is None or ref == 0:
        return "-"
    return f"{(new / ref - 1.0) * 100:+.1f}%"


def main() -> None:
    parser = argparse.ArgumentParser(description="分析参数扫描结果")
    parser.add_argument("--dir", default="results/sweep", help="扫描结果目录（*.jsonl）")
    parser.add_argument("--baseline", default="awq-baseline", help="参照配置名")
    parser.add_argument("--csv", default=None, help="输出逐 (config, workload) 明细 CSV")
    args = parser.parse_args()

    paths = sorted(
        p for p in glob.glob(os.path.join(args.dir, "*.jsonl"))
        if not os.path.basename(p).startswith(("mem_", "dataset_"))
    )
    if not paths:
        print(f"{args.dir} 下没有结果 JSONL")
        return

    samples = load_samples(paths)
    # 透视表：config -> workload -> metrics
    table: dict[str, dict[str, dict]] = {}
    for s in samples:
        table.setdefault(s["config"], {})[s["workload"]] = s["metrics"]

    configs = list(table.keys())
    workloads = sorted({w for ws in table.values() for w in ws})
    if args.baseline not in table:
        print(f"警告：baseline {args.baseline!r} 不在结果中，可选项：{sorted(configs)}")
    ordered = ([args.baseline] if args.baseline in table else []) + \
        sorted(c for c in configs if c != args.baseline)

    def med_across(cfg: str, key: str) -> float | None:
        vals = [m[key] for m in table[cfg].values() if m.get(key) is not None]
        return statistics.median(vals) if vals else None

    base_ttft = med_across(args.baseline, "ttft_ms_p50") if args.baseline in table else None
    base_tp = med_across(args.baseline, "global_throughput_tok_s") if args.baseline in table else None

    header = ["config", "workloads", "ttft_p50_med", "tpot_p50_med", "throughput_med",
              "ttft_vs_base", "tp_vs_base"]
    rows = []
    for cfg in ordered:
        ttft = med_across(cfg, "ttft_ms_p50")
        tpot = med_across(cfg, "tpot_ms_p50")
        tp = med_across(cfg, "global_throughput_tok_s")
        rows.append([
            cfg, len(table[cfg]),
            round(ttft, 2) if ttft is not None else "-",
            round(tpot, 2) if tpot is not None else "-",
            round(tp, 1) if tp is not None else "-",
            _pct(ttft, base_ttft), _pct(tp, base_tp),
        ])

    widths = [max(len(header[i]), *(len(str(r[i])) for r in rows)) for i in range(len(header))]
    print(f"== 配置总览（各负载稳态中位数，再跨 {len(workloads)} 个负载取中位数；参照 {args.baseline}）==")
    print("  ".join(h.ljust(w) for h, w in zip(header, widths)))
    for row in rows:
        print("  ".join(str(v).ljust(w) for v, w in zip(row, widths)))

    if base_tp is not None and base_ttft is not None:
        print("\n== 各负载最优配置（相对 baseline）==")
        for w in workloads:
            cands = [(c, table[c][w]) for c in configs if w in table[c]]
            if not cands:
                continue
            best_tp = max(cands, key=lambda x: x[1].get("global_throughput_tok_s") or -1)
            best_ttft = min(cands, key=lambda x: x[1].get("ttft_ms_p50") or float("inf"))
            base_m = table.get(args.baseline, {}).get(w)
            tp_txt = _pct(best_tp[1].get("global_throughput_tok_s"), base_m.get("global_throughput_tok_s") if base_m else None)
            ttft_txt = _pct(best_ttft[1].get("ttft_ms_p50"), base_m.get("ttft_ms_p50") if base_m else None)
            print(f"{w:16s} 吞吐最优 {best_tp[0]:20s} {tp_txt:>8s} | "
                  f"TTFT 最优 {best_ttft[0]:20s} {ttft_txt:>8s}")

    if args.csv:
        parent = os.path.dirname(args.csv)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["engine_config", "workload", "ttft_ms_p50_med", "ttft_ms_p90_med",
                             "tpot_ms_p50_med", "global_throughput_tok_s_med"])
            for cfg in ordered:
                for w in sorted(table[cfg]):
                    m = table[cfg][w]
                    writer.writerow([
                        cfg, w,
                        "" if m.get("ttft_ms_p50") is None else round(m["ttft_ms_p50"], 3),
                        "" if m.get("ttft_ms_p90") is None else round(m["ttft_ms_p90"], 3),
                        "" if m.get("tpot_ms_p50") is None else round(m["tpot_ms_p50"], 3),
                        "" if m.get("global_throughput_tok_s") is None else round(m["global_throughput_tok_s"], 3),
                    ])
        print(f"\nCSV 已写入 {args.csv}")


if __name__ == "__main__":
    main()
