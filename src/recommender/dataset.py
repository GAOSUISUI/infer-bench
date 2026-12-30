"""数据集构建：实验 JSONL -> (负载特征, 引擎配置, 性能) 样本表。

- 跨 repeats 取中位数，降低单次噪声（计划书 5 节风险对策）
- repeats>=3 时剔除 repeat_idx=0：首跑为冷启动（真实引擎首次处理该规模时会触发
  CUDA graph 捕获/编译，TTFT 出现 5~16 倍离群），前后对比已确认剔除后组内 CV 正常
- 样本粒度：(engine_config, workload) 一条；特征向量取自 workload_features
"""

from __future__ import annotations

import statistics

from inferbench.storage import read_jsonl

# 特征键与 WorkloadSpec.features() 严格一致
FEATURE_KEYS = [
    "num_requests", "concurrency",
    "input_tokens_min", "input_tokens_max", "input_tokens_mean",
    "output_tokens_min", "output_tokens_max", "output_tokens_mean",
    "shared_prefix_tokens", "shared_prefix_ratio",
]

# 汇总时保留的中位数指标
METRIC_KEYS = [
    "ttft_ms_p50", "ttft_ms_p90", "tpot_ms_p50", "e2e_ms_p50",
    "global_throughput_tok_s", "total_output_tokens", "wall_time_s",
]


def load_samples(jsonl_paths: list[str]) -> list[dict]:
    """读多份 JSONL，按 (engine_config, workload) 聚合中位数，返回样本列表。"""
    grouped: dict[tuple[str, str], list[dict]] = {}
    for path in jsonl_paths:
        for r in read_jsonl(path):
            grouped.setdefault((r["engine_config"], r["workload"]), []).append(r)

    samples = []
    for (config, workload), rs in grouped.items():
        steady = sorted(rs, key=lambda r: r.get("repeat_idx", 0))
        if len(steady) >= 3:
            steady = [r for r in steady if r.get("repeat_idx", 0) != 0] or steady
        sample = {
            "config": config,
            "workload": workload,
            "features": {k: steady[0]["workload_features"][k] for k in FEATURE_KEYS},
            "metrics": {},
        }
        for k in METRIC_KEYS:
            vals = [r[k] for r in steady if r.get(k) is not None]
            sample["metrics"][k] = statistics.median(vals) if vals else None
        samples.append(sample)
    return samples


def configs_of(samples: list[dict]) -> list[str]:
    return sorted({s["config"] for s in samples})


def default_config(samples: list[dict]) -> str:
    """默认配置：优先 fp16 baseline（未做任何优化的基线），其次含 baseline，再其次 fp16。"""
    names = configs_of(samples)
    for pat in ("fp16-baseline", "baseline", "fp16"):
        hits = [n for n in names if pat in n.lower()]
        if hits:
            return hits[0]
    return names[0]


def featurize(features: dict) -> list[float]:
    return [float(features[k]) for k in FEATURE_KEYS]
