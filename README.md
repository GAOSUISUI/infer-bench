# infer-bench

面向生产负载的 LLM 推理服务**成本–延迟优化**：评测框架 + 负载-配置-性能数据集 + 负载感知配置推荐器。

纯 Python 实现，不改推理引擎内核；评测端通过 OpenAI 兼容 HTTP 接口与推理引擎（vLLM）解耦，
本地用 Mock 引擎即可跑通全流程。

完整可视化报告：[`results/v2/report.html`](results/v2/report.html)（浏览器直接打开）
博客草稿：[`BLOG.md`](BLOG.md)

---

## 核心结果

**RTX 3090 · Qwen2.5-7B-Instruct · vLLM 0.8.5 · 504 条记录（6 配置 × 28 负载 × 3 repeats）**

| 配置 | TTFT p50 (ms) | 全局吞吐 (tok/s) | 显存峰值 (MB) | 成本 (¥/M 输出 tok) |
|---|---:|---:|---:|---:|
| fp16-baseline | 49.7 | 175.5 | 22186 | 2.37 |
| fp16-prefix-cache | 49.8 | 172.2 | 22186 | 2.42 |
| fp16-spec-decode | 270.6 | 127.0 | 22776 | 3.28 |
| **awq-baseline** | **39.5** | **401.8** | 22278 | **1.04** |
| awq-prefix-cache | 38.4 | 403.3 | 22278 | 1.03 |
| awq-spec-decode | 284.5 | 201.6 | 23414 | 2.07 |

> 表中为 28 种负载各自中位数后再取中位数；成本 = 卡时单价 ¥1.5/h ÷ (吞吐 × 3600) × 1e6。

**关键发现**

- **AWQ INT4 是主效应**：相对 FP16，全局吞吐约 2.3x，TTFT 下降约 20%，单位 token 成本降至 44%。
- **Prefix Cache 只在长共享前缀场景有收益**：900 token 前缀几乎无感，3800 token 前缀下 `prefix3800-c8` TTFT 从 65.9ms 降至 58.0ms（约 12%）。
- **Ngram 投机解码在合成负载上全面劣化**：随机词填充的 prompt 缺少可复用的 ngram，草稿命中率趋近 0，只付额外开销（真实对话回放待补）。
- **配置推荐器（LightGBM 回归，按负载形态整组留出 28 种负载）**：相比默认 `fp16-baseline`，TTFT 目标 28/28 胜出、平均 +28.3%（距 oracle 1.1%）；吞吐目标 28/28 胜出、平均 +127.0%（距 oracle 0.7%）。

---

## 三层结构

| 层 | 内容 | 位置 |
|---|---|---|
| 层 1 基础层 | 负载生成 → 压测采集 → 指标落盘 → 矩阵编排 → Mock 引擎 | `src/inferbench/` |
| 层 2 核心层 | 数据集构建 + 负载感知配置推荐器（LightGBM）+ 留出验证 | `src/recommender/` |
| 层 3 叙事层 | 真实负载回放（ShareGPT）+ 成本建模 + 报告可视化 | `replay.py`、`cost.py`、`scripts/report.py` |

## 仓库结构

```
src/inferbench/          层 1：metrics / workloads / client / runner / storage / matrix / mock_engine
                         replay（ShareGPT 回放）/ cost（成本建模）
src/recommender/         层 2：dataset（聚合样本）/ model（LightGBM）/ validate（留一负载验证）
scripts/
  run_mock.py            启动本地 Mock 引擎（无 GPU 开发/回归）
  smoke_test.py          端到端冒烟测试（无 GPU 可跑）
  run_matrix.py          CLI：执行实验矩阵
  summarize.py           汇总表格 + CSV（可选对齐显存日志）
  check_data.py          数据集质量门禁（字段/数值/重复数/CV）
  train_recommender.py   推荐器留出验证
  prepare_replay.py      从 ShareGPT / LMSYS 抽样生成回放请求
  eval_ppl.py            WikiText-2 困惑度评测（量化精度线，vLLM 离线）
  report.py              生成单文件 HTML 报告（内联 SVG，无第三方依赖）
  mem_logger.py          显存采样（nvidia-smi）
  run_gpu_v2.sh          GPU 一键跑批：逐配置启停 vLLM + 显存采样
  run_gpu_replay_ppl.sh  GPU 一键跑批：回放矩阵 + WikiText-2 PPL 精度对比
configs/
  smoke.yaml             冒烟最小矩阵
  workloads_v2.yaml      v2 合成负载网格（28 种形态）
  vllm_v2/               6 个引擎配置（fp16/awq × baseline/prefix-cache/spec-decode）
  workloads_replay.yaml  ShareGPT 回放负载（4 种）
  vllm_replay/           回放实验的 6 个引擎配置
results/v2/              发布物：dataset_v2.jsonl、report.html、summary_*.csv
```

---

## 快速开始

### 本地（无 GPU，Mock 引擎）

```bash
pip install -r requirements.txt

python scripts/smoke_test.py                      # 端到端冒烟（Mock 引擎全流程）

python scripts/check_data.py results/v2/dataset_v2.jsonl --min-records 500
python scripts/train_recommender.py --data results/v2/dataset_v2.jsonl --objective ttft_ms_p50
python scripts/train_recommender.py --data results/v2/dataset_v2.jsonl --objective global_throughput_tok_s --maximize
python scripts/report.py --data results/v2/dataset_v2.jsonl --gpu "RTX 3090" --gpu-price 1.5 \
    --output results/v2/report.html
```

### 真实引擎（GPU，以 AutoDL RTX 3090 / 4090 为例）

```bash
pip install -r requirements-gpu.txt    # vllm==0.8.5 + transformers==4.51.3（必须钉 4.x）

# 一键跑 v2 全量矩阵：逐个配置启停 vLLM、自动显存采样
bash scripts/run_gpu_v2.sh             # 6 配置 × 28 负载 × 3 repeats = 504 条
# 完成后下载 results/v2/ 做质量门禁、汇总、推荐器验证与报告
```

回放 / 精度评测（脚本已就绪）：

```bash
# 1) 准备 ShareGPT 回放请求（本地或 GPU 机均可）
python scripts/prepare_replay.py --input data/sharegpt_v4.3_cleaned_split.json \
    --num 200 --output data/replay_sharegpt.jsonl
python scripts/prepare_replay.py --input data/sharegpt_v4.3_cleaned_split.json \
    --num 100 --multi-turn --max-input-tokens 2000 --output data/replay_sharegpt_multiturn.jsonl

# 2) 一键跑回放矩阵 + PPL（需先把 data/replay_*.jsonl 上传到 GPU 机）
bash scripts/run_gpu_replay_ppl.sh

# 也可分步执行：
# 回放矩阵（6 配置 × 4 负载 × 3 repeats = 72 条）
CFG_DIR=configs/vllm_replay OUT_DIR=results/replay bash scripts/run_gpu_v2.sh

# WikiText-2 PPL 精度对比
HF_ENDPOINT=https://hf-mirror.com python scripts/eval_ppl.py \
    --model /path/qwen2.5-7b --label fp16 --output results/ppl.jsonl
HF_ENDPOINT=https://hf-mirror.com python scripts/eval_ppl.py \
    --model /path/qwen2.5-7b-awq --label awq --output results/ppl.jsonl
```

---

## 指标与口径

| 指标 | 定义 |
|---|---|
| TTFT | 首 token 延迟（流式响应第一个 chunk 的时间） |
| TPOT | 首 token 之后平均每个输出 token 的延迟 |
| 全局吞吐 | 总输出 token / 墙钟时间 |
| 显存峰值 | nvidia-smi 1s 采样，按每条记录时间窗（`timestamp_ms` + `wall_time_s`）对齐取最大值 |
| 成本 | `¥/M 输出 tok = 卡时单价 ÷ (全局吞吐 × 3600) × 1e6` |
| 精度 | WikiText-2 困惑度 PPL（滑动窗口 512，vLLM 离线 prompt_logprobs） |

**数据处理约定**

- 同一 `(engine_config, workload)` 重复 3 次；`repeats >= 3` 时剔除 `repeat_idx = 0`（真实引擎首跑有 CUDA graph 捕获/编译冷启动伪影，实测 TTFT 可达稳态 5–16 倍），对稳态重复取中位数。
- 质量门禁 `scripts/check_data.py`：必填字段齐全、数值合法、分组重复数一致、组内稳态 CV ≤ 0.15。
- 推荐器验证采用**按负载形态整组留出**（leave-one-workload-out），训练/测试负载形态不重叠；
  对比口径：推荐配置 vs 默认配置（`fp16-baseline`）vs oracle（该负载实测最优配置）。

## 数据说明

`results/v2/dataset_v2.jsonl`：504 条样本，每行一条压测记录，主要字段：

- `engine_config`（如 `awq-prefix-cache`）、`workload`（如 `long4k-c2`）、`repeat_idx`
- `workload_features`：`num_requests`、`concurrency`、`input_tokens_{min,max,mean}`、`output_tokens_{min,max,mean}`、`shared_prefix_tokens`、`shared_prefix_ratio`
- 指标：`ttft_ms_{p50,p90,mean}`、`tpot_ms_{p50,p90}`、`e2e_ms_p50`、`global_throughput_tok_s`、`decode_throughput_tok_s_p50`、`total_output_tokens`、`wall_time_s`
- `timestamp`、`timestamp_ms`、`env`

---

## 局限性

- 仅覆盖单卡单模型（RTX 3090 / Qwen2.5-7B），结论不可直接外推到多卡并行或更大模型。
- 合成负载对 ngram 投机解码不友好；ShareGPT 回放矩阵与 PPL 精度对比脚本已就绪，待 GPU 运行补充。
- 成本模型只按全局输出吞吐粗算，未计入输入 token、空闲率与调度开销。
- 本项目为个人研究与作品项目，不提供长期维护支持。

## License

[MIT](LICENSE)
