"""真实负载回放（层 3）：从 ShareGPT / LMSYS-Chat-1M 抽样构造请求。

流程：
1. scripts/prepare_replay.py 从原始数据集抽样 -> 规范化请求 JSONL（预处理一次）
2. matrix YAML 中 workloads 条目写 source: replay + file: <预处理文件>
3. 回放请求与合成负载走同一套压测/落盘管线，特征向量按实际请求分布导出
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from .workloads import RequestSpec


def _iter_raw_records(path: str | Path) -> Iterator[dict]:
    """迭代原始数据集记录：支持 JSON 数组（ShareGPT）和 JSONL（LMSYS-Chat-1M）。"""
    p = Path(path)
    if p.suffix.lower() == ".jsonl":
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)
    else:
        with p.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            yield from data
        elif isinstance(data, dict):
            yield data


def _reservoir_sample(records: Iterator[dict], k: int, rng: random.Random) -> list[dict]:
    """蓄水池抽样：大数据集（100 万条）流式抽样，内存 O(k)。"""
    result: list[dict] = []
    for i, rec in enumerate(records):
        if i < k:
            result.append(rec)
        else:
            j = rng.randint(0, i)
            if j < k:
                result[j] = rec
    return result


def _turns(record: dict) -> list[tuple[str, str]]:
    """归一化对话轮次为 [(role, text)]，role ∈ {user, assistant}。"""
    if "conversations" in record:  # ShareGPT: from=human/gpt
        raw = [
            (str(t.get("from", "")).lower(), str(t.get("value", "")))
            for t in record.get("conversations", []) if isinstance(t, dict)
        ]
    elif "conversation" in record:  # LMSYS-Chat-1M: role=user/assistant
        raw = [
            (str(t.get("role", "")).lower(), str(t.get("content", "")))
            for t in record.get("conversation", []) if isinstance(t, dict)
        ]
    else:
        raise ValueError("无法识别的对话格式：缺 conversations/conversation 字段")

    turns = []
    for role, text in raw:
        if role in ("human", "user"):
            turns.append(("user", text))
        elif role in ("gpt", "assistant", "model"):
            turns.append(("assistant", text))
    return turns


def build_prompt(record: dict, multi_turn: bool = False) -> str:
    turns = _turns(record)
    if not multi_turn:
        for role, text in turns:
            if role == "user" and text.strip():
                return text.strip()
        return ""
    parts = []
    for role, text in turns:
        text = text.strip()
        if not text:
            continue
        parts.append(("User: " if role == "user" else "Assistant: ") + text)
    return "\n".join(parts)


def build_replay_requests(
    raw_path: str | Path,
    num_requests: int,
    output_tokens: tuple[int, int] = (64, 256),
    seed: int = 42,
    multi_turn: bool = False,
    max_input_tokens: int | None = 3000,
) -> list[RequestSpec]:
    """从原始数据集抽样并构造规范化请求列表。

    max_input_tokens: 估计输入 token（按词数）上限，过滤超长对话，保证
    输入 + max_tokens 不超过引擎的 max-model-len；None 表示不过滤。
    """
    rng = random.Random(seed)
    # 有长度过滤时多抽一些候补，避免过滤后不够数
    records = _reservoir_sample(_iter_raw_records(raw_path), num_requests * (4 if max_input_tokens else 2), rng)

    requests: list[RequestSpec] = []
    for rec in records:
        try:
            prompt = build_prompt(rec, multi_turn=multi_turn)
        except ValueError:
            continue
        if not prompt:
            continue
        input_tokens = max(len(prompt.split()), 1)  # 词数近似 token 数（与合成负载同口径）
        if max_input_tokens is not None and input_tokens > max_input_tokens:
            continue
        max_tokens = rng.randint(*output_tokens)
        requests.append(
            RequestSpec(
                request_id=f"replay-{len(requests):04d}",
                prompt=prompt,
                max_tokens=max_tokens,
                input_tokens=input_tokens,
            )
        )
        if len(requests) >= num_requests:
            break

    if len(requests) < num_requests:
        raise ValueError(f"可用对话不足：需要 {num_requests}，只抽到 {len(requests)}")
    return requests


def save_requests(requests: list[RequestSpec], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for r in requests:
            f.write(json.dumps({
                "request_id": r.request_id,
                "prompt": r.prompt,
                "max_tokens": r.max_tokens,
                "input_tokens": r.input_tokens,
            }, ensure_ascii=False) + "\n")


def load_requests(path: str | Path) -> list[RequestSpec]:
    requests = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            requests.append(
                RequestSpec(
                    request_id=rec["request_id"],
                    prompt=rec["prompt"],
                    max_tokens=int(rec["max_tokens"]),
                    input_tokens=int(rec["input_tokens"]),
                )
            )
    return requests


@dataclass
class ReplayWorkload:
    """回放负载：请求来自真实数据集样本，特征由实际请求分布计算。"""

    name: str
    requests: list[RequestSpec]
    concurrency: int = 1
    source: str = ""
    shared_prefix_tokens: int = 0

    def features(self) -> dict:
        ins = [r.input_tokens for r in self.requests]
        outs = [r.max_tokens for r in self.requests]
        mean = lambda v: round(sum(v) / len(v), 1)
        return {
            "num_requests": len(self.requests),
            "concurrency": self.concurrency,
            "input_tokens_min": min(ins),
            "input_tokens_max": max(ins),
            "input_tokens_mean": mean(ins),
            "output_tokens_min": min(outs),
            "output_tokens_max": max(outs),
            "output_tokens_mean": mean(outs),
            "shared_prefix_tokens": self.shared_prefix_tokens,
            "shared_prefix_ratio": 0.0,
            "source": "replay",
            "source_file": self.source,
        }


def load_replay_workload(
    path: str | Path,
    name: str,
    concurrency: int = 1,
    num_requests: int | None = None,
) -> ReplayWorkload:
    requests = load_requests(path)
    if num_requests is not None and len(requests) > num_requests:
        requests = requests[:num_requests]
    if not requests:
        raise ValueError(f"回放请求文件为空: {path}")
    return ReplayWorkload(
        name=name,
        requests=requests,
        concurrency=concurrency,
        source=str(path),
    )
