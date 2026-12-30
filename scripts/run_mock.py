"""启动本地 Mock 引擎。

用法：python scripts/run_mock.py [--port 8321]
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import uvicorn  # noqa: E402

from inferbench.mock_engine import app  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="启动 infer-bench Mock 引擎")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8321)
    args = parser.parse_args()

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
