"""CLI: 量化精度评测（WikiText-2 困惑度 PPL）—— M2 精度评测线。

用 vLLM 离线推理计算滑动窗口 PPL（window=512 非重叠切块，每块预测块内 token）。
同一模型目录分别以 FP16 与 AWQ 版本运行，即可得到量化前后的 PPL 对比。

用法（GPU 机）：
  HF_ENDPOINT=https://hf-mirror.com python scripts/eval_ppl.py \
      --model /root/autodl-tmp/qwen2.5-7b --output results/ppl.jsonl --label fp16
  HF_ENDPOINT=https://hf-mirror.com python scripts/eval_ppl.py \
      --model /root/autodl-tmp/qwen2.5-7b-awq --output results/ppl.jsonl --label awq

说明：
- 文本来源：默认自动下载 Salesforce/wikitext 的 wikitext-2-raw-v1 test split；
  若 datasets 库缺失会回退到 huggingface_hub + pandas 读 parquet。
  也可用 --text-file 指向本地纯文本（离线/自定义语料）。
- --max-windows 可限制窗口数做快速冒烟（默认 0 = 全量）。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path


def ppl_from_nll(nll_sum: float, n_tokens: int) -> float:
    """PPL = exp(平均负对数似然)。"""
    if n_tokens <= 0:
        return float("inf")
    return math.exp(nll_sum / n_tokens)


def load_text(args) -> str:
    if args.text_file:
        return Path(args.text_file).read_text(encoding="utf-8")

    # 1) datasets 库
    e1 = None
    try:
        from datasets import load_dataset  # type: ignore
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=args.split)
        return "\n\n".join(str(t) for t in ds["text"])
    except Exception as exc:
        e1 = exc

    # 2) 回退：hf_hub_download 下载 parquet + pandas 读取
    try:
        from huggingface_hub import hf_hub_download  # type: ignore
        import pandas as pd  # type: ignore

        fname = f"wikitext-2-raw-v1/{args.split}-00000-of-00001.parquet"
        path = hf_hub_download("Salesforce/wikitext", fname, repo_type="dataset")
        df = pd.read_parquet(path)
        return "\n\n".join(df["text"].astype(str).tolist())
    except Exception as exc:
        raise SystemExit(
            "加载 WikiText-2 失败（datasets 与 parquet 回退均失败）。\n"
            f"  datasets 错误: {e1}\n  parquet 错误: {exc}\n"
            "可先 pip install datasets；或设置 HF_ENDPOINT=https://hf-mirror.com 后重试；"
            "或用 --text-file 指定本地文本。"
        )


def make_windows(token_ids: list[int], window: int, max_windows: int = 0) -> list[list[int]]:
    """非重叠滑窗切块（每块至少 2 个 token 才能算下一个 token 的似然）。"""
    windows = [token_ids[i:i + window] for i in range(0, len(token_ids), window)]
    windows = [w for w in windows if len(w) >= 2]
    if max_windows and max_windows > 0:
        windows = windows[:max_windows]
    return windows


def compute_total_nll(outputs, windows: list[list[int]]) -> tuple[float, int]:
    """从 RequestOutput.prompt_logprobs 累加负对数似然与 token 数。

    prompt_logprobs[i] 是第 i 个提示 token 的 logprob 字典（第 0 个位置为 None），
    预测目标为第 i 个 token 在给定前 i-1 个 token 下的对数概率。
    """
    total_nll = 0.0
    n_tokens = 0
    for out, w in zip(outputs, windows):
        pl = getattr(out, "prompt_logprobs", None)
        if not pl:
            continue
        for i in range(1, len(w)):
            if i >= len(pl):
                break
            d = pl[i]
            if not d:
                continue
            tid = w[i]
            entry = d.get(tid)
            if entry is None:
                if len(d) != 1:
                    continue
                entry = next(iter(d.values()))
            lp = getattr(entry, "logprob", entry)
            if lp is None:
                continue
            total_nll -= float(lp)
            n_tokens += 1
    return total_nll, n_tokens


def main() -> None:
    parser = argparse.ArgumentParser(description="WikiText-2 PPL 精度评测（vLLM 离线）")
    parser.add_argument("--model", required=True, help="模型目录（FP16 或 AWQ 权重目录）")
    parser.add_argument("--label", default=None, help="结果标签（如 fp16 / awq），默认用模型目录名")
    parser.add_argument("--text-file", default=None, help="本地纯文本语料（覆盖 WikiText-2）")
    parser.add_argument("--split", default="test", choices=["test", "validation", "train"])
    parser.add_argument("--window", type=int, default=512, help="滑动窗口 token 数")
    parser.add_argument("--max-windows", type=int, default=0, help="最多评估窗口数（0=全量）")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--output", default="results/ppl.jsonl", help="结果 JSONL（追加写入）")
    args = parser.parse_args()

    text = load_text(args)
    print(f"语料加载完成: {len(text)} 字符（来源: {args.text_file or 'wikitext2/' + args.split}）")

    from vllm import LLM, SamplingParams  # 延迟导入：GPU 环境才需要

    print(f"加载模型: {args.model} (dtype={args.dtype})")
    llm = LLM(
        model=args.model,
        dtype=args.dtype,
        max_model_len=max(args.max_model_len, args.window + 16),
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    tokenizer = llm.get_tokenizer()
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    windows = make_windows(token_ids, args.window, args.max_windows)
    print(f"token 数: {len(token_ids)}，窗口数: {len(windows)} (window={args.window})")

    sampling = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=1, detokenize=False)
    prompts = [{"prompt_token_ids": w} for w in windows]

    t0 = time.time()
    outputs = llm.generate(prompts, sampling)
    elapsed = time.time() - t0

    total_nll, n_tokens = compute_total_nll(outputs, windows)
    ppl = ppl_from_nll(total_nll, n_tokens)
    rec = {
        "label": args.label or Path(args.model).name,
        "model": args.model,
        "dataset": "wikitext2" if not args.text_file else f"file:{args.text_file}",
        "split": args.split,
        "window": args.window,
        "n_windows": len(windows),
        "n_tokens": n_tokens,
        "nll_sum": round(total_nll, 4),
        "perplexity": round(ppl, 4),
        "elapsed_s": round(elapsed, 1),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"PPL = {ppl:.4f}  (n_tokens={n_tokens}, windows={len(windows)}, {elapsed:.1f}s)")
    print(f"结果已追加写入 {out}")


if __name__ == "__main__":
    main()
