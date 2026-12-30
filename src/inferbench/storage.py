"""结果 JSONL 落盘与读取。"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

SCHEMA_VERSION = 1


def make_record(
    summary_dict: dict,
    workload_features: dict,
    repeat_idx: int,
    env_metadata: dict | None = None,
) -> dict:
    """组装一条实验记录：负载特征 x 引擎配置 -> 指标。"""
    return {
        "schema_version": SCHEMA_VERSION,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "timestamp_ms": time.time_ns() // 1_000_000,
        "repeat_idx": repeat_idx,
        "workload_features": workload_features,
        **summary_dict,
        "env": env_metadata or {},
    }


def append_jsonl(path: str | Path, record: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict]:
    records = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records
