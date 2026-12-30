"""本地 Mock 引擎（FastAPI）。

通过请求头模拟不同引擎配置，使整条数据管线在无 GPU 环境下可开发、可回归测试：
- X-Mock-TTFT-MS: 首 token 延迟（毫秒）
- X-Mock-TPOT-MS: 每 token 解码延迟（毫秒）

严格保证 1 个 SSE chunk = 1 个输出 token，客户端按 chunk 计数即准确。
换真实引擎（vLLM/SGLang）时只需改 YAML 的 endpoint 与 headers，评测代码零改动。
"""

from __future__ import annotations

import asyncio
import json
import time

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

app = FastAPI(title="infer-bench mock engine", version="0.1.0")


@app.get("/health")
def health():
    return {"status": "ok"}


def _estimate_prompt_tokens(messages: list[dict]) -> int:
    total_words = 0
    for m in messages or []:
        content = m.get("content") or ""
        if isinstance(content, str):
            total_words += len(content.split())
        else:  # 多模态 content 列表，取文本段
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    total_words += len(part["text"].split())
    return max(total_words, 1)


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    ttft_ms = float(request.headers.get("X-Mock-TTFT-MS", 50.0))
    tpot_ms = float(request.headers.get("X-Mock-TPOT-MS", 10.0))
    max_tokens = int(body.get("max_tokens") or 64)
    model = body.get("model") or "mock-model"
    prompt_tokens = _estimate_prompt_tokens(body.get("messages"))

    async def event_stream():
        t_start = time.perf_counter()
        await asyncio.sleep(ttft_ms / 1000)

        for i in range(max_tokens):
            chunk = {
                "id": "mock-0",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": model,
                "choices": [{"index": 0, "delta": {"content": "tok "}, "finish_reason": None}],
            }
            yield f"data: {json.dumps(chunk)}\n\n"
            await asyncio.sleep(tpot_ms / 1000)

        final = {
            "id": "mock-0",
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": max_tokens,
                "total_tokens": prompt_tokens + max_tokens,
            },
        }
        yield f"data: {json.dumps(final)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")
