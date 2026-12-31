# LLM 推理调优不再是玄学：用 504 条实测数据训练一个负载感知的配置推荐器

> 项目仓库：https://github.com/GAOSUISUI/infer-bench
> 一句话：在 RTX 3090 上对 Qwen2.5-7B 跑了 6 种推理配置 × 28 种负载形态的真实压测（504 条记录），训练一个 LightGBM 推荐器，让新负载不用调参就能拿到接近专家调优的性能——TTFT 平均提升 28.3%，吞吐平均提升 127%。

---

## 1. 问题：推理服务的配置选型，目前主要靠经验

给一个 LLM 推理服务选配置，通常要回答一堆互相牵制的问题：

- 用 FP16 还是 AWQ INT4？量化省显存、提吞吐，但会不会伤延迟？
- 开不开 Prefix Caching？共享前缀长的时候才划算吧？
- 投机解码（speculative decoding）要不要上？`ngram` 对什么负载有用？

这些开关的收益**强依赖负载形态**——并发数、输入输出长度分布、前缀共享比例。靠专家经验和直觉调参，换一个新业务负载就要重来一遍；排个全量网格搜索又太贵。

所以这个项目做的事很具体：**把"负载特征 → 配置 → 性能指标"建成数据集，训练一个模型，给定新负载直接推荐配置。**

---

## 2. 方法：三层结构，纯 Python 不碰内核

| 层 | 做什么 |
|---|---|
| 层 1 基础层 | 评测框架：四种负载生成（单请求 / 并发 / 长上下文 / 共享前缀）、OpenAI 兼容异步流式压测、TTFT/TPOT/吞吐/显存指标落盘、矩阵编排、可选的 Mock 引擎（无 GPU 也能跑通全流程） |
| 层 2 核心层 | 负载感知配置推荐器：LightGBM 回归 + 按负载形态整组留出验证 |
| 层 3 叙事层 | ShareGPT 真实负载回放、成本建模（¥/M tokens）、单文件 HTML 报告 |

评测端只通过 `/v1/chat/completions` 与推理引擎交互，换引擎只改 YAML，不碰 vLLM 内核。

---

## 3. 实验设置

- **硬件**：AutoDL RTX 3090（24GB）单卡
- **模型**：`Qwen/Qwen2.5-7B-Instruct`，FP16 与 AWQ INT4（`Qwen2.5-7B-Instruct-AWQ`）两套权重
- **引擎**：vLLM 0.8.5（`max-model-len 8192`，`gpu-memory-utilization 0.90`）
- **6 种配置**：`{fp16, awq} × {baseline, prefix-cache, ngram spec-decode}`
- **28 种负载形态**：并发 1~32、输入 32~4200 token、输出 32~1024 token、共享前缀 0/900/3800 token、混合长度与解码密集型
- **重复 3 次**：`6 × 28 × 3 = 504` 条记录；**剔除第一次重复**（见坑 2），取稳态中位数

---

## 4. 结果：AWQ 是主效应，另外两个开关要看场景

28 种负载各自取中位数、再取中位数（成本按卡时 ¥1.5/h 折算）：

| 配置 | TTFT p50 (ms) | 全局吞吐 (tok/s) | 显存峰值 (MB) | 成本 (¥/M 输出 tok) |
|---|---:|---:|---:|---:|
| fp16-baseline | 49.7 | 175.5 | 22186 | 2.37 |
| fp16-prefix-cache | 49.8 | 172.2 | 22186 | 2.42 |
| fp16-spec-decode | 270.6 | 127.0 | 22776 | 3.28 |
| **awq-baseline** | **39.5** | **401.8** | 22278 | **1.04** |
| awq-prefix-cache | 38.4 | 403.3 | 22278 | 1.03 |
| awq-spec-decode | 284.5 | 201.6 | 23414 | 2.07 |

三个结论：

1. **AWQ INT4 是最确定的收益**：吞吐约为 FP16 的 2.3 倍，TTFT 降约 20%，单位 token 成本从 ¥2.37 降到 ¥1.04。
2. **Prefix Cache 只在长共享前缀时值得开**：900 token 前缀下收益几乎测不出来；3800 token 前缀 + 并发 8 时，`prefix3800-c8` 的 AWQ TTFT 从 65.9ms 降到 58.0ms（约 12%）。短前缀场景开它只是多一点记账开销。
3. **Ngram 投机解码在合成负载上全面劣化**：合成 prompt 是随机词拼的，没有可复用的 n-gram 结构，草稿命中率趋近 0，纯付额外开销（长上下文 TTFT 甚至放大 14 倍）。我当时以为"真实对话回放会反转这个结论"——后来真跑了，并没有，见 4.1。

> **口径校正（重要，待参数扫描实验验证）**：核对 vLLM 0.8.5 源码发现，24GB 卡 serving 场景默认引擎是 V1，而 V1 下 **prefix caching 默认开启**（再传 `--enable-prefix-caching` 是空操作），因此 v2 中 `baseline` 与 `prefix-cache` 两臂实际是同一份配置，上面第 2 条观察到的差异应视为噪声而非前缀缓存的收益边界；另外 **ngram 投机解码在 V1 下默认回退 V0**（`_warn_or_fallback`），而 baseline 走的是 V1，所以第 3 条中 spec-decode 的劣化混入了 V0/V1 引擎差异。仓库里的参数扫描（`configs/vllm_sweep/`、`scripts/run_gpu_all.sh`）专门加入了 `awq-no-prefix-cache`（真正关闭前缀缓存）以及 `awq-v0-baseline` / `awq-spec-v1` 引擎对照，结果出来后以该实验为准修正本节与第 4.1/5 节的相关表述。

### 4.1 真实负载回放（ShareGPT V4.3）：结论基本不变

用 ShareGPT V4.3 清洗版抽样（单轮 200 条 + 多轮 100 条）构造了 4 种回放负载，6 配置 × 4 负载 × 3 repeats = 72 条，质量门禁 PASS：

| 回放负载 | TTFT p50 fp16 → awq (ms) | 吞吐 fp16 → awq (tok/s) | AWQ 吞吐倍数 |
|---|---:|---:|---:|
| 单轮 c1 | 35.4 → 23.9 | 48.2 → 121.8 | 2.53x |
| 单轮 c4 | 42.7 → 28.6 | 178.6 → 426.7 | 2.39x |
| 单轮 c8 | 44.9 → 31.4 | 333.9 → 757.0 | 2.27x |
| 多轮 c4（输入均值 ~860 token） | 48.0 → 40.4 | 174.2 → 399.3 | 2.29x |

- **AWQ 依然是主效应**：吞吐 2.27–2.53x，TTFT 降 16–33%。
- **Prefix Cache 在无共享前缀的真实对话上确实没有收益**（差异在 ±2% 噪声内）——和合成负载的结论一致。
- **Ngram 投机解码在真实对话上依然劣化**：单轮吞吐降 6–35%，多轮降 38–62%，多轮 TTFT 从 40–48ms 升到 286–388ms。实测否定了"真实对话会反转"的猜测：ngram 投机解码适合的是**输出大量复用输入片段**的负载（摘要、改代码、翻译），普通聊天没有这个结构。
- 多轮长上下文同样出现 repeat0 冷启动伪影（AWQ 多轮 c4 首跑 TTFT 344.6ms vs 稳态 40.4ms），验证了剔除 repeat0 的口径在真实负载上也必要。

### 4.2 量化精度：PPL +6.6% 换 2.3x 吞吐

WikiText-2 test（window=512，298,493 token，vLLM 离线 `prompt_logprobs`）：

| 模型 | PPL | 相对 FP16 |
|---|---:|---:|
| FP16 | 10.114 | — |
| AWQ INT4 | 10.784 | +6.6% |

用 6.6% 的困惑度代价换 2.3 倍吞吐、44% 的单位成本——对大多数在线服务是划算的 trade-off；对质量敏感的离线任务可以直接退回 FP16。

---

## 5. 推荐器：28 个留出负载全部胜过默认配置

做法不复杂但刻意避免了数据泄漏：

- **样本**：每个 `(配置, 负载)` 取 3 次稳态重复的中位数
- **特征**：并发数、请求数、输入/输出 token 的均值与极值、共享前缀 token 数及占比
- **模型**：每个目标指标一个 LightGBM 回归（TTFT、吞吐等），推理时对 6 种配置各预测一次，按目标方向取最优
- **验证**：**按负载形态整组留出**（leave-one-workload-out，28 种负载轮着当测试集，训练/测试的负载形态不重叠），对比三档：推荐配置 vs 默认配置（fp16-baseline）vs oracle（该负载实测最优配置）

结果（28 个留出负载）：

| 目标 | 胜过默认配置 | 平均相对提升 | 距 oracle 的差距 |
|---|---:|---:|---:|
| TTFT（越小越好） | **28 / 28** | **+28.3%** | 1.1% |
| 吞吐（越大越好） | **28 / 28** | **+127.0%** | 0.7% |

推荐器基本会把 AWQ 作为第一选择，并在长共享前缀负载上切到 `awq-prefix-cache`，同时避开 ngram 投机解码的陷阱配置。换句话说，它学到的规则和人工专家一致——但换负载不用再重调。

---

## 6. 踩过的坑（这部分往往比结果更有价值）

1. **vLLM 0.8.5 与 transformers 5.x 冲突**：pip 默认装最新的 transformers 5.x，vLLM 初始化直接崩。`transformers==4.51.3` 钉死后一次通过，已写进 `requirements-gpu.txt`。
2. **第一轮压测有冷启动伪影**：真实引擎第一次跑某种长度会触发 CUDA graph 捕获 / 编译，TTFT 可达稳态的 5~16 倍，单次 warmup 消不掉（不同 prompt 长度触发不同捕获）。最后在聚合阶段直接剔除 `repeat_idx=0`，168 组里 56 组受过影响。
3. **Mock 引擎只能验证管线，不能产出数字**：HTTP/SSE 客户端每 chunk 约 3.5ms 解析开销会把 TPOT 托底到 ~15.5ms，掩盖服务端的真实差异。Mock 的价值是本地冒烟，真数字必须上 GPU。
4. **管道方向性 bug**：最大化目标的"提升%"公式沿用了最小化的符号（已修），说明每加一个目标方向都要补一条对照断言。

数据质量门禁 `scripts/check_data.py` 每次都会检查字段完整性、数值合法性、分组重复数与组内稳态 CV，全量 504 条通过。

---

## 7. 局限与下一步

- 目前只有**单卡单模型**（3090 + Qwen2.5-7B），多卡并行 / MoE 结论不能直接外推
- 真实负载只覆盖 ShareGPT 抽样的 4 种回放负载（72 条），未覆盖 LMSYS-Chat-1M 与在线到达分布；ngram 投机解码在回放上仍劣化，需要"输出复用输入"型负载才能体现价值
- PPL 只在 WikiText-2 上评估，未做下游任务准确率评测
- 成本模型目前只按全局输出吞吐折算，没算输入 token、空闲率与调度开销
- v2 存在两处引擎口径混杂（V1 默认开 prefix caching 使 baseline 与 prefix-cache 两臂等价；ngram 投机解码回退 V0），需以 `results/sweep` 参数扫描的校正实验为准
- 可选增强：训练 EAGLE draft head，在 Python 层做投机长度随负载调整的实验

---

## 8. 复现

```bash
git clone https://github.com/GAOSUISUI/infer-bench.git
cd infer-bench
pip install -r requirements.txt

python scripts/smoke_test.py                      # 无 GPU 端到端冒烟
python scripts/check_data.py results/v2/dataset_v2.jsonl --min-records 500
python scripts/check_data.py results/replay/dataset_replay.jsonl --min-records 72
python scripts/train_recommender.py --data results/v2/dataset_v2.jsonl --objective ttft_ms_p50
python scripts/report.py --data results/v2/dataset_v2.jsonl --gpu "RTX 3090" --gpu-price 1.5 \
    --replay-data results/replay/dataset_replay.jsonl --ppl results/ppl.jsonl \
    --output results/v2/report.html
```

GPU 机跑全量矩阵：`bash scripts/run_gpu_v2.sh`；跑回放 + PPL：`bash scripts/run_gpu_replay_ppl.sh`。
完整可视化报告见仓库 `results/v2/report.html`。
