"""并发压测执行 + 指标聚合。"""

from __future__ import annotations

import asyncio
import time

import httpx

from .client import stream_one
from .metrics import RequestMetrics, aggregate
from .workloads import RequestSpec


async def run_workload(
    endpoint: str,
    requests: list[RequestSpec],
    headers: dict[str, str] | None = None,
    concurrency: int = 1,
    model: str = "mock-model",
) -> tuple[list[RequestMetrics], float]:
    """按并发上限执行一批请求，返回（单请求指标列表, 墙钟秒数）。"""
    sem = asyncio.Semaphore(concurrency)
    metrics: list[RequestMetrics] = []

    async with httpx.AsyncClient() as client:

        async def worker(spec: RequestSpec) -> None:
            async with sem:
                m = await stream_one(
                    client,
                    endpoint,
                    spec.request_id,
                    spec.prompt,
                    spec.max_tokens,
                    spec.input_tokens,
                    headers=headers,
                    model=model,
                )
                metrics.append(m)

        t0 = time.perf_counter()
        await asyncio.gather(*(worker(r) for r in requests))
        wall_time_s = time.perf_counter() - t0

    return metrics, wall_time_s


def run_workload_summary(
    endpoint: str,
    requests: list[RequestSpec],
    engine_config: str,
    workload_name: str,
    headers: dict[str, str] | None = None,
    concurrency: int = 1,
    model: str = "mock-model",
):
    """同步入口：执行并聚合为 RunSummary。"""
    metrics, wall_time_s = asyncio.run(
        run_workload(endpoint, requests, headers, concurrency, model)
    )
    summary = aggregate(metrics, engine_config, workload_name, wall_time_s)
    return summary, metrics


def warmup_request(
    endpoint: str,
    spec: RequestSpec,
    headers: dict[str, str] | None = None,
    model: str = "mock-model",
) -> None:
    """发送一次与首个请求同规模的预热请求（触发引擎编译/缓存），不计入指标。

    背景：真实引擎首次处理某规模 prefill 时会触发 CUDA graph 捕获/自动调优，
    导致首个 repeat 的 TTFT 出现 ~1s 级伪影（实测 3090 上 1079ms vs 稳定态 69ms）。
    """
    async def _one():
        async with httpx.AsyncClient() as client:
            await stream_one(
                client, endpoint, "warmup", spec.prompt, spec.max_tokens,
                spec.input_tokens, headers=headers, model=model,
            )

    try:
        asyncio.run(_one())
    except Exception as e:
        print(f"[warmup] failed (ignored): {e}")
