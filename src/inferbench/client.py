"""OpenAI 兼容异步流式压测客户端（httpx）。

- 以 SSE 流式读取 /v1/chat/completions 响应
- TTFT = 发出请求到收到首个含内容的 chunk
- 每个 delta chunk 记 1 个输出 token（Mock 引擎严格 1 chunk=1 token；
  真实引擎若返回 usage 字段则优先使用 usage 计数）
"""

from __future__ import annotations

import json
import time

import httpx

from .metrics import RequestMetrics


async def stream_one(
    client: httpx.AsyncClient,
    endpoint: str,
    request_id: str,
    prompt: str,
    max_tokens: int,
    input_tokens: int,
    headers: dict[str, str] | None = None,
    model: str = "mock-model",
    timeout_s: float = 300.0,
) -> RequestMetrics:
    """发送单条流式请求并采集指标。"""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
    }
    t0 = time.perf_counter()
    ttft_ms: float | None = None
    output_tokens = 0

    async with client.stream(
        "POST", endpoint, json=payload, headers=headers or {}, timeout=timeout_s
    ) as resp:
        resp.raise_for_status()
        usage_tokens: int | None = None
        async for line in resp.aiter_lines():
            if not line.startswith("data: "):
                continue
            data = line[len("data: "):].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue
            if usage_tokens is None and isinstance(chunk.get("usage"), dict):
                usage_tokens = chunk["usage"].get("completion_tokens")
            choices = chunk.get("choices") or []
            delta = choices[0].get("delta", {}) if choices else {}
            if delta.get("content"):
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000
                output_tokens += 1

    e2e_ms = (time.perf_counter() - t0) * 1000
    if usage_tokens is not None:
        output_tokens = usage_tokens

    if ttft_ms is None:
        raise RuntimeError(f"request {request_id}: 未收到任何内容 chunk")

    decode_s = max((e2e_ms - ttft_ms) / 1000, 1e-9)
    tpot_ms = (e2e_ms - ttft_ms) / output_tokens if output_tokens > 0 else None
    decode_tp = (output_tokens - 1) / decode_s if output_tokens > 1 else None

    return RequestMetrics(
        request_id=request_id,
        ttft_ms=ttft_ms,
        tpot_ms=tpot_ms,
        e2e_ms=e2e_ms,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        decode_throughput_tok_s=decode_tp,
    )
