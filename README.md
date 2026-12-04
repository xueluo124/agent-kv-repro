# agent-kv-repro

Agent KV-cache 压缩复现实验的代码、补丁、结果与实验日志（2026-10-11 ~ 10-21，服务器 8× RTX 5090 32G）。

覆盖五组实验：传统方法 × LongBench（阶段0）、RocketKV/RocketKV-MT（阶段1）、EpiCache（阶段2）、CommitKV/AgentKV 自写 harness 与原生框架复现、以及控制变量「开销 vs 成效」评测。所有数字出处见 `docs/实验日志/00~16`。

## 目录结构

```
commitkv/              自写 ReAct benchmark harness + CommitKV/AgentKV 实现（全自研）
agentkv/
  engine/              Mini-SGLang 推理引擎 fork（AgentKV phase-aware 淘汰 + r1kv + 并发缺陷修复）
  experiment/          τ²-bench / BFCL 实验 runners 与启动脚本
  tau2-patches/        tau2-bench 侧的三个修改文件（session_id 续写、user simulator 轮换）
patches/
  rocketkv.patch       对 NVlabs/RocketKV 的修改（本地模型路径、login 修复等，9 文件）
  kvcache-factory.patch  对 Zefan-Cai/KVCache-Factory 的修改（3 文件）
  ml-epicache.patch    对 apple/ml-epicache 的修改（csrc/build.py）
  ml-epicache-convert.patch  convert 脚本 tokenizer 改本地路径（LoCoMo/RealTalk）
scripts/
  run_ablation.py      控制变量评测调度器（8 卡动态槽位 + 断点续跑）
  aggregate_ablation.py  结果聚合（LB_avg_15/13 + 显存/延迟/吞吐/压缩率）
scbench/
  run_scbench.py       SCBench 评测入口（load_data 已改本地路径）
results/               结果数据：控制变量 ablation CSV、MATH-500 FullKV 结果与日志
docs/实验日志/          00~16 全量实验日志（环境、踩坑、数字出处）
```

## 实验矩阵

| 实验 | 方法 | 模型 | 框架 | Benchmark | 关键结果（出处） |
|---|---|---|---|---|---|
| 阶段0 | PyramidKV / SnapKV / H2O / StreamingLLM（+ full-KV） | Llama-3.1-8B-Instruct | KVCache-Factory | LongBench | 窗口打分类掉点小（~1.6–1.8）；recency-only 掉最多（−6.63）（日志 03） |
| 阶段1 | RocketKV（rocket @256/512） | Llama-3.1-8B-Instruct | RocketKV 官方实现 | LongBench | 与论文 Table 2 对齐（日志 14） |
| 阶段1 | RocketKV-MT（rocket / rocket_mt @1024） | Llama-3.1-8B-Instruct | RocketKV 官方实现 | SCBench | rocket-1024 = 26.48 ≈ 论文 26.6；retr_string 14.43；full-KV 与 rocket_mt 在 32G 上 11/12 OOM（日志 14） |
| CommitKV | fullkv / snapkv / commitkv（自写 harness） | Qwen3-14B → Qwen3-8B | 自写 harness | MATH-500 / FRAMES / GPQA / Bamboogle / AIME25 | 工具调用段删除效应 D_pre 1.31 → D_post 0.58；推理段 0.96 → 0.92（日志 04/05/09/10） |
| AgentKV | agentkv / rkv / none / streamingllm | Qwen3-8B | Mini-SGLang（τ²-bench 原生） | τ²-bench airline | agentkv-768 = 0.3878 ≈ 论文 0.40，唯一跨 budget 稳健（日志 11/12/13） |
| AgentKV | agentkv vs none | Qwen3-8B | Mini-SGLang | BFCL multi_turn_base | agentkv 10.00% vs none 0.00%，~9× 加速（日志 12） |
| AgentKV | 三方法对比 | Qwen3-8B | Mini-SGLang | FRAMES | 8B 三方法打平（0.15/0.15/0.15）——压缩优势被模型错误淹没（日志 12） |
| 阶段2 | EpiCache（clustering + pair，budget 4K） | Qwen2.5-7B-Instruct | EpiCache 官方实现 | LoCoMo / RealTalk | F1 0.2684 / 0.1642（内部代理分）（日志 15） |
| 控制变量 | rocket / topk / baseline（144 组合） | Llama-3.1-8B-Instruct | RocketKV 官方实现 | LB13（LongBench 13 集） | budget=512 精度打平；rocket +38% 延迟；topk O(S²) 打分长上下文 OOM（日志 16、results/） |

## 复现指引

### commitkv harness（自研，无第三方依赖）

```bash
cd commitkv
python run.py --method {fullkv,snapkv,commitkv,agentkv} \
  --benchmark {math500,frames_socrates,gpqa,bamboogle,aime25} \
  --budget 4096 --max_samples 20 --model_path /path/to/Qwen3 \
  --data_dir data --frames_cache frames_cache
```

- ReAct 协议、注意力捕获、token 级淘汰、评分全链路在 harness 内实现，见 `agent.py` / `kv_compress.py` / `commitkv.py`。
- `python run_simple.py` 为单轮生成版（`\boxed{}` 提取）。
- 纯逻辑单测：`python -m pytest tests/`（9 项）。
- FRAMES 需 Wikipedia 文档：`fetch_frames_cache.py` 为离线抓取方案（Wikipedia 直连不可达时的替代）。

### AgentKV（Mini-SGLang 引擎 fork）

```bash
cd agentkv/engine && pip install -e .
# 启动引擎后，模型 id 用 qwen3-8b-minisglang
cd ../experiment
bash scripts/run_tau2.sh    # τ²-bench airline
bash scripts/run_bfcl.sh    # BFCL multi_turn_base
```

- 引擎内含 AgentKV phase-aware 淘汰（`python/minisgl/eviction/`）与三类并发缺陷修复（session 续写校验 / 超时重发 / 请求表打满），细节见 `docs/实验日志/11`。
- `tau2-patches/` 中的三个文件覆盖到 tau2-bench fork 对应路径（`src/tau2/runner/build.py`、`src/tau2/user/user_simulator.py`、`src/tau2/utils/llm_utils.py`），修复 user simulator 非追加消息渲染与 append-only session 校验的冲突。

### 补丁应用

```bash
git clone https://github.com/NVlabs/RocketKV && cd RocketKV && git apply ../../patches/rocketkv.patch
git clone https://github.com/Zefan-Cai/KVCache-Factory && cd KVCache-Factory && git apply ../../patches/kvcache-factory.patch
git clone https://github.com/apple/ml-epicache && cd ml-epicache && git apply ../../patches/ml-epicache.patch ../../patches/ml-epicache-convert.patch
```

### 控制变量评测（开销 vs 成效）

- `scripts/run_ablation.py`：在 8 卡并行跑 (method, budget, dataset) 组合（baseline/topk/rocket × 4 档 budget × LB 16 数据集，144 组合），RocketKV 官方实现 + `venv_rocketkv`。
- `scripts/aggregate_ablation.py`：聚合出 `results/ablation_*.csv`（LB_avg_15/13、峰值显存、总延迟、decode 吞吐、压缩率）。
- SCBench：`scbench/run_scbench.py`（load_data 已改本地路径），其余文件取自 SCBench 上游仓库。

复现所用上游版本：RocketKV @ `63637c8`、KVCache-Factory @ `68cd955`、ml-epicache @ `e3b31e4`、tau2-bench @ `b7ea907`（本地浅克隆记录的版本号）。

## 已知缺口（如实标注）

- SCBench full-KV 与 rocket_mt 在 32G 显存上 11/12 任务 OOM（论文在 H100 80G 上跑）；2-GPU 尝试因 SCBench 自定义 eval 与多卡不兼容失败。
- GPQA 数据 gated（需 HF token）未下载；FRAMES 的 Wikipedia 直连不可达，用缓存方案替代。
- EpiCache 官方 GPT 评分未跑（需 API key），RealTalk 报告的是 run_epicache.py 内部 F1 代理分。
- τ²-bench 原始仿真产物（73M task.log / llm_debug）未入库，需要可单独提供。

## 同步状态（2026-12 服务器只读审计）

- `/data/xule/kv_workspace/{agentkv,rocketkv,commitkv}` 与本仓库代码逐文件一致（远端无多余代码文件）。
- `scripts/`、`scbench/`、`ml-epicache-convert.patch`、`results/math500/math500_fullkv_4096.json` 为审计中从服务器恢复的本地缺失文件；EpiCache 部分经 `docker cp` 从已停止容器 `xule_kv` 只读恢复，未重启容器、未影响他人任务。

## 许可

- 本仓库自有代码（`commitkv/`、`agentkv/experiment/`、补丁、脚本）：MIT License。
- `agentkv/engine/` 来自 Mini-SGLang（sgl-project，MIT），保留其 LICENSE；`tau2-patches/` 修改自 sierra-research/tau2-bench（Apache-2.0）。
- 上游仓库版权归原作者所有。
