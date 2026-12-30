"""留出验证（计划书 3.2 第 4 步）：留出负载划分，对比 推荐配置 vs 默认配置 vs 专家调优（oracle）。

留出方式：按负载形态（workload 名）整组留出，保证训练/测试负载形态不重叠。
"""

from __future__ import annotations

from .dataset import configs_of, default_config
from .model import ConfigPredictor, is_minimize


def leave_one_workload_out(samples: list[dict], objective: str, minimize: bool | None = None):
    """返回逐负载对比行 + 汇总。"""
    minimize = is_minimize(objective, minimize)
    configs = configs_of(samples)
    default = default_config(samples)
    workloads = sorted({s["workload"] for s in samples})

    rows = []
    for holdout in workloads:
        train = [s for s in samples if s["workload"] != holdout]
        held = [s for s in samples if s["workload"] == holdout]
        if not train or not held:
            continue
        actual = {s["config"]: s["metrics"][objective] for s in held}
        if any(v is None for v in actual.values()):
            continue
        features = held[0]["features"]

        predictor = ConfigPredictor(configs, objective, minimize).fit(train)
        rec = predictor.recommend(features)

        rec_val, default_val = actual[rec], actual[default]
        oracle_val = (min if minimize else max)(actual.values())
        if minimize:
            gain = (default_val - rec_val) / default_val * 100 if rec_val < default_val else 0.0
        else:
            gain = (rec_val - default_val) / default_val * 100 if rec_val > default_val else 0.0
        rows.append({
            "holdout": holdout,
            "recommended_config": rec,
            "recommended_value": rec_val,
            "default_config": default,
            "default_value": default_val,
            "oracle_config": (min if minimize else max)(actual, key=actual.get),
            "oracle_value": oracle_val,
            "gain_vs_default_pct": gain,
            "oracle_gap_pct": abs(rec_val - oracle_val) / oracle_val * 100,
        })

    summary = {
        "objective": objective,
        "minimize": minimize,
        "num_holdouts": len(rows),
        "mean_gain_vs_default_pct": sum(r["gain_vs_default_pct"] for r in rows) / len(rows) if rows else 0.0,
        "mean_oracle_gap_pct": sum(r["oracle_gap_pct"] for r in rows) / len(rows) if rows else 0.0,
        "num_beats_default": sum(1 for r in rows if r["gain_vs_default_pct"] > 0),
    }
    return rows, summary


def format_report(rows: list[dict], summary: dict) -> str:
    lines = [
        f"目标指标: {summary['objective']} ({'最小化' if summary['minimize'] else '最大化'})",
        f"留出负载数: {summary['num_holdouts']}，胜过默认配置: {summary['num_beats_default']}",
        f"平均提升(vs 默认): {summary['mean_gain_vs_default_pct']:.1f}%，"
        f"平均距 oracle 差距: {summary['mean_oracle_gap_pct']:.1f}%",
        "",
        f"{'holdout':<16}{'推荐':<18}{'推荐值':>12}{'默认值':>12}{'oracle':>12}{'提升%':>8}",
    ]
    for r in rows:
        lines.append(
            f"{r['holdout']:<16}{r['recommended_config']:<18}"
            f"{r['recommended_value']:>12.2f}{r['default_value']:>12.2f}"
            f"{r['oracle_value']:>12.2f}{r['gain_vs_default_pct']:>8.1f}"
        )
    return "\n".join(lines)
