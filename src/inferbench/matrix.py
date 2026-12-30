"""实验矩阵编排：引擎配置 x 负载形态，全交叉展开并执行。"""

from __future__ import annotations

import platform
from dataclasses import dataclass
from pathlib import Path

import yaml

from .replay import ReplayWorkload, load_replay_workload
from .runner import run_workload_summary, warmup_request
from .storage import append_jsonl, make_record
from .workloads import WorkloadSpec, generate_requests


@dataclass
class EngineConfig:
    name: str
    headers: dict[str, str]


def load_matrix(path: str) -> dict:
    cfg_path = Path(path).resolve()
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_config_dir"] = str(cfg_path.parent)
    wf = cfg.get("workloads_file")
    if wf:
        wf_path = Path(wf)
        if not wf_path.is_absolute():
            wf_path = cfg_path.parent / wf_path
        with wf_path.open("r", encoding="utf-8") as f:
            wl_cfg = yaml.safe_load(f)
        cfg["workloads"] = wl_cfg["workloads"] if isinstance(wl_cfg, dict) else wl_cfg
    return cfg


def _resolve_path(p: str, config_dir: str) -> Path:
    path = Path(p)
    if path.is_absolute() or path.exists():
        return path
    return Path(config_dir) / path


def _replay_spec(wl: dict, config_dir: str) -> ReplayWorkload:
    path = _resolve_path(wl["file"], config_dir)
    return load_replay_workload(
        path,
        name=wl["name"],
        concurrency=wl.get("concurrency", 1),
        num_requests=wl.get("num_requests"),
    )


def expand_specs(matrix_cfg: dict) -> list[tuple[EngineConfig, WorkloadSpec | ReplayWorkload]]:
    """展开为 (引擎配置, 负载) 全交叉列表。"""
    pairs: list[tuple[EngineConfig, WorkloadSpec | ReplayWorkload]] = []
    config_dir = matrix_cfg.get("_config_dir", ".")
    for ec in matrix_cfg["engine_configs"]:
        engine = EngineConfig(name=ec["name"], headers=ec.get("headers") or {})
        for wl in matrix_cfg["workloads"]:
            if wl.get("source") == "replay":
                pairs.append((engine, _replay_spec(wl, config_dir)))
                continue
            spec = WorkloadSpec(
                name=wl["name"],
                num_requests=wl["num_requests"],
                concurrency=wl["concurrency"],
                input_tokens=tuple(wl["input_tokens"]),
                output_tokens=tuple(wl["output_tokens"]),
                shared_prefix_tokens=wl.get("shared_prefix_tokens", 0),
                seed=wl.get("seed", 42),
            )
            pairs.append((engine, spec))
    return pairs


def env_metadata() -> dict:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
    }


def run_matrix(
    matrix_path: str,
    endpoint: str,
    repeats: int,
    output_path: str,
    model: str | None = None,
) -> list[dict]:
    """执行矩阵，结果逐条追加到 JSONL。"""
    cfg = load_matrix(matrix_path)
    if endpoint is None:
        endpoint = cfg["endpoint"]
    if repeats is None:
        repeats = cfg.get("repeats", 1)
    if model:
        cfg["model"] = model

    records = []
    env = env_metadata()
    model = cfg.get("model", "mock-model")
    for engine, spec in expand_specs(cfg):
        requests = spec.requests if isinstance(spec, ReplayWorkload) else generate_requests(spec)
        warmup_request(endpoint, requests[0], headers=engine.headers, model=model)
        for rep in range(repeats):
            summary, _ = run_workload_summary(
                endpoint=endpoint,
                requests=requests,
                engine_config=engine.name,
                workload_name=spec.name,
                headers=engine.headers,
                concurrency=spec.concurrency,
                model=model,
            )
            summary.extras = {
                "mock_ttft_ms": engine.headers.get("X-Mock-TTFT-MS"),
                "mock_tpot_ms": engine.headers.get("X-Mock-TPOT-MS"),
            }
            record = make_record(
                summary_dict=_summary_to_row(summary),
                workload_features=spec.features(),
                repeat_idx=rep,
                env_metadata=env,
            )
            append_jsonl(output_path, record)
            records.append(record)
            print(
                f"[done] engine={engine.name} workload={spec.name} "
                f"repeat={rep} ttft_p50={record['ttft_ms_p50']}ms "
                f"global_tp={record['global_throughput_tok_s']}tok/s"
            )
    return records


def _summary_to_row(summary) -> dict:
    from .metrics import summary_to_dict

    return summary_to_dict(summary)
