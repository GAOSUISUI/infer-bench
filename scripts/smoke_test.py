"""端到端冒烟测试（无 GPU 可跑）：启动 Mock 引擎 -> 跑小矩阵 -> 校验指标。

用法：python scripts/smoke_test.py
退出码 0 = 全部通过。
"""

from __future__ import annotations

import os
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import httpx  # noqa: E402
import uvicorn  # noqa: E402

from inferbench.matrix import run_matrix  # noqa: E402
from inferbench.mock_engine import app  # noqa: E402
from inferbench.storage import read_jsonl  # noqa: E402
from inferbench.workloads import WorkloadSpec, generate_requests  # noqa: E402

PORT = 8399
ENDPOINT = f"http://127.0.0.1:{PORT}/v1/chat/completions"


def wait_health(timeout_s: float = 15.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            r = httpx.get(f"http://127.0.0.1:{PORT}/health", timeout=1.0)
            if r.status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.2)
    raise RuntimeError("Mock 引擎未在超时内就绪")


def main() -> int:
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=PORT, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    wait_health()
    print("[1/4] Mock 引擎已启动")

    # 校验负载生成器：共享前缀负载的前缀必须一致
    spec = WorkloadSpec(
        name="smoke-prefix", num_requests=4, concurrency=2,
        input_tokens=(60, 60), output_tokens=(8, 8), shared_prefix_tokens=40,
    )
    reqs = generate_requests(spec)
    prefixes = {r.prompt.rsplit(" ", 40)[0] for r in reqs}
    assert len(prefixes) == 1, "共享前缀负载的前缀不一致"
    print("[2/4] 负载生成器校验通过")

    # 小矩阵端到端
    config_yaml = os.path.join(os.path.dirname(__file__), "..", "configs", "smoke.yaml")
    output = os.path.join(os.path.dirname(__file__), "..", "results", "smoke_test.jsonl")
    if os.path.exists(output):
        os.remove(output)
    records = run_matrix(config_yaml, ENDPOINT, repeats=1, output_path=output)
    assert len(records) == 2, f"期望 2 条记录，实际 {len(records)}"

    # 校验指标口径：Mock 引擎 TTFT 应接近 X-Mock-TTFT-MS
    for r in records:
        declared = float(r["extras"]["mock_ttft_ms"])
        assert r["ttft_ms_p50"] > 0, "TTFT 必须为正"
        assert r["total_output_tokens"] > 0, "输出 token 必须为正"
        # 允许调度/网络开销 30ms
        assert abs(r["ttft_ms_p50"] - declared) < 30, (
            f"TTFT {r['ttft_ms_p50']} 偏离声明值 {declared} 过大"
        )
        assert r["tpot_ms_p50"] is not None and r["tpot_ms_p50"] > 0
    print("[3/4] 矩阵执行与指标口径校验通过")

    saved = read_jsonl(output)
    assert len(saved) == 2 and all("workload_features" in r for r in saved)
    print(f"[4/4] JSONL 落盘校验通过（{output}）")

    server.should_exit = True
    thread.join(timeout=5)
    print("\nSMOKE TEST: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
