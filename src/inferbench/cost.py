"""成本建模（层 3）：GPU 租用单价 -> 单位 token 成本。

口径：按“全局输出吞吐”折算——单卡跑满 1 小时能产出 throughput*3600 个输出 token，
成本 = 卡时单价 / 产出 token 数。输入 token 不计入（口径与计划书 2.1 一致）。
"""

from __future__ import annotations


def cost_per_million_output_tokens(throughput_tok_s: float, price_per_hour: float) -> float:
    """折算每百万输出 token 的成本（货币单位与 price_per_hour 一致）。"""
    if throughput_tok_s <= 0:
        return float("inf")
    return price_per_hour / (throughput_tok_s * 3600.0) * 1e6


def run_cost(wall_time_s: float, price_per_hour: float) -> float:
    """单次压测的卡时成本。"""
    return wall_time_s / 3600.0 * price_per_hour


def workload_cost_per_million(total_output_tokens: float, wall_time_s: float, price_per_hour: float) -> float:
    """按实际运行折算每百万输出 token 成本（与吞吐口径互为一致）。"""
    if total_output_tokens <= 0:
        return float("inf")
    return run_cost(wall_time_s, price_per_hour) / total_output_tokens * 1e6
