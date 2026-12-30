"""负载生成器：单流短请求 / 并发批量 / 长上下文 / 共享前缀多轮对话。

每次生成请求的同时导出负载特征向量（随结果落盘，供层 2 推荐器使用）。
"""

from __future__ import annotations

import random
from dataclasses import dataclass

_VOCAB = [
    "the", "of", "and", "to", "in", "a", "is", "that", "for", "it",
    "model", "inference", "token", "latency", "throughput", "cache",
    "batch", "prefix", "quantization", "decode", "context", "request",
    "engine", "serving", "memory", "gpu", "config", "workload", "benchmark",
]


@dataclass
class RequestSpec:
    """单条待发送请求。"""

    request_id: str
    prompt: str
    max_tokens: int
    input_tokens: int  # 估计值（词数近似 token 数）


@dataclass
class WorkloadSpec:
    """负载形态定义。"""

    name: str
    num_requests: int
    concurrency: int
    input_tokens: tuple[int, int]  # [min, max]
    output_tokens: tuple[int, int]
    shared_prefix_tokens: int = 0  # >0 表示共享前缀负载
    seed: int = 42

    def features(self) -> dict:
        """负载特征向量（层 2 推荐器输入）。"""
        in_lo, in_hi = self.input_tokens
        out_lo, out_hi = self.output_tokens
        return {
            "num_requests": self.num_requests,
            "concurrency": self.concurrency,
            "input_tokens_min": in_lo,
            "input_tokens_max": in_hi,
            "input_tokens_mean": (in_lo + in_hi) / 2,
            "output_tokens_min": out_lo,
            "output_tokens_max": out_hi,
            "output_tokens_mean": (out_lo + out_hi) / 2,
            "shared_prefix_tokens": self.shared_prefix_tokens,
            "shared_prefix_ratio": round(self.shared_prefix_tokens / max(in_lo, 1), 4),
        }


def _random_text(rng: random.Random, num_words: int) -> str:
    return " ".join(rng.choice(_VOCAB) for _ in range(num_words))


def generate_requests(spec: WorkloadSpec) -> list[RequestSpec]:
    """按负载形态生成请求列表。"""
    rng = random.Random(spec.seed)
    requests: list[RequestSpec] = []
    prefix_text = _random_text(rng, spec.shared_prefix_tokens) if spec.shared_prefix_tokens > 0 else None

    for i in range(spec.num_requests):
        in_lo, in_hi = spec.input_tokens
        input_tokens = rng.randint(in_lo, in_hi)
        out_lo, out_hi = spec.output_tokens
        max_tokens = rng.randint(out_lo, out_hi)

        if prefix_text is not None:
            body_words = max(input_tokens - spec.shared_prefix_tokens, 1)
            prompt = f"{prefix_text} {_random_text(rng, body_words)}"
            total_input = spec.shared_prefix_tokens + body_words
        else:
            prompt = _random_text(rng, input_tokens)
            total_input = input_tokens

        requests.append(
            RequestSpec(
                request_id=f"{spec.name}-{i:04d}",
                prompt=prompt,
                max_tokens=max_tokens,
                input_tokens=total_input,
            )
        )
    return requests


def workload_features(spec: WorkloadSpec) -> dict:
    return spec.features()
