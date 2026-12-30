"""指标定义与聚合：TTFT / TPOT / 吞吐，p50/p90 分位数。

口径（与计划书 2.1 节一致）：
- TTFT: 首 token 延迟（毫秒）
- TPOT: 平均每输出 token 延迟（毫秒），= (e2e - ttft) / (output_tokens - 1)
- 单请求吞吐: 解码阶段 tokens/s = (output_tokens - 1) / decode_s
- 全局吞吐: 总输出 token / 墙钟时间
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class RequestMetrics:
    """单请求指标。"""

    request_id: str
    ttft_ms: float
    tpot_ms: float | None  # output_tokens <= 1 时为 None
    e2e_ms: float
    input_tokens: int
    output_tokens: int
    decode_throughput_tok_s: float | None


@dataclass
class RunSummary:
    """一次 workload 运行（可含多次重复）聚合后的指标。"""

    engine_config: str
    workload: str
    num_requests: int
    ttft_ms_p50: float
    ttft_ms_p90: float
    ttft_ms_mean: float
    tpot_ms_p50: float | None
    tpot_ms_p90: float | None
    e2e_ms_p50: float
    decode_throughput_tok_s_p50: float | None
    global_throughput_tok_s: float
    total_output_tokens: int
    wall_time_s: float
    extras: dict = field(default_factory=dict)


def _percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=float), q))


def aggregate(
    metrics: list[RequestMetrics],
    engine_config: str,
    workload: str,
    wall_time_s: float,
) -> RunSummary:
    """把一批单请求指标聚合成 RunSummary。"""
    ttfts = [m.ttft_ms for m in metrics]
    e2es = [m.e2e_ms for m in metrics]
    tpots = [m.tpot_ms for m in metrics if m.tpot_ms is not None]
    decodes = [m.decode_throughput_tok_s for m in metrics if m.decode_throughput_tok_s is not None]
    total_out = sum(m.output_tokens for m in metrics)

    return RunSummary(
        engine_config=engine_config,
        workload=workload,
        num_requests=len(metrics),
        ttft_ms_p50=_percentile(ttfts, 50),
        ttft_ms_p90=_percentile(ttfts, 90),
        ttft_ms_mean=float(np.mean(ttfts)),
        tpot_ms_p50=_percentile(tpots, 50) if tpots else None,
        tpot_ms_p90=_percentile(tpots, 90) if tpots else None,
        e2e_ms_p50=_percentile(e2es, 50),
        decode_throughput_tok_s_p50=_percentile(decodes, 50) if decodes else None,
        global_throughput_tok_s=total_out / wall_time_s if wall_time_s > 0 else 0.0,
        total_output_tokens=total_out,
        wall_time_s=wall_time_s,
    )


def summary_to_dict(summary: RunSummary) -> dict:
    return {
        "engine_config": summary.engine_config,
        "workload": summary.workload,
        "num_requests": summary.num_requests,
        "ttft_ms_p50": round(summary.ttft_ms_p50, 3),
        "ttft_ms_p90": round(summary.ttft_ms_p90, 3),
        "ttft_ms_mean": round(summary.ttft_ms_mean, 3),
        "tpot_ms_p50": round(summary.tpot_ms_p50, 3) if summary.tpot_ms_p50 is not None else None,
        "tpot_ms_p90": round(summary.tpot_ms_p90, 3) if summary.tpot_ms_p90 is not None else None,
        "e2e_ms_p50": round(summary.e2e_ms_p50, 3),
        "decode_throughput_tok_s_p50": (
            round(summary.decode_throughput_tok_s_p50, 3)
            if summary.decode_throughput_tok_s_p50 is not None
            else None
        ),
        "global_throughput_tok_s": round(summary.global_throughput_tok_s, 3),
        "total_output_tokens": summary.total_output_tokens,
        "wall_time_s": round(summary.wall_time_s, 3),
        "extras": summary.extras,
    }
