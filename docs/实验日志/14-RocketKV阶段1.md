# 14 · RocketKV 阶段1（LongBench + SCBench 复现）

**日期**：2026-10-19
**状态**：环境跑通，LongBench/SCBench 六路并行运行中；发现 32GB 硬件的 OOM 限制

---

## 一、目标

按师兄路线，阶段1 复现 RocketKV（+ RocketKV-MT），用论文原模型 Llama-3.1-8B-Instruct：
- **通用 benchmark**：LongBench（full-KV baseline + rocket @256/512，对齐论文 Table 2：52.2 / 51.1@256 / 51.9@512）。
- **多轮 benchmark**：SCBench（baseline + rocket + rocket_mt @1024，对齐论文 Table 4：49.9 / 26.6 / 44.3）。

## 二、Blackwell 环境适配（核心坑）

RocketKV 锁死的 `torch==2.4.1` 和 `flash-attn==2.6.3` **都不支持 sm_120（RTX 5090）**：

| 组件 | 原锁定 | 问题 | 改用 |
|---|---|---|---|
| torch | 2.4.1 | 不支持 sm_120（需 2.7.0+ / CUDA 12.8） | 复用 base `torch 2.7.0+cu128`（`--system-site-packages`） |
| flash-attn | 2.6.3 | 无 sm_120 支持 | 源码编译 `flash-attn==2.7.4.post1`（`FLASH_ATTN_CUDA_ARCHS=120`，nvcc 12.8，40s 编完） |

- `venv_rocketkv`：`python3 -m venv --system-site-packages`（复用 base torch 2.7.0），装 transformers 4.45.2 + datasets 2.21.0 + accelerate 0.34.2 + flash-attn 2.7.4.post1 + eval 依赖（rouge/evaluate/rich/tree_sitter 等）。
- 验证：`flash_attn_func(q,k,v,causal=True)` 在 sm_120 上正常输出。

## 三、数据准备

### LongBench（16 英文数据集）
- `THUDM/LongBench` 的 loading script 硬编码 `https://huggingface.co/.../data.zip`，`HF_ENDPOINT` 只改 API 不改这个 URL → 卡死。
- 改法：从 `https://hf-mirror.com/datasets/THUDM/LongBench/resolve/main/data.zip`(114M) 直接下，解压出 `data/<task>.jsonl`，用 `Dataset.from_dict` 转 Arrow（schema: input/context/answers/length/dataset/language/all_classes/_id）→ `dataset/longbench/`。

### SCBench（12 任务）
- 复用已有 `/workspace/scbench_data`(12 jsonl)，`Dataset.from_list` 转 Arrow（multi_turns 各任务字段不同，自动推断）。
- **修 2 个截断文件**（原 curl 下载被切断）：
  - `scbench_repoqa.jsonl`：16.3M → 26.0M（应有 26013895）。
  - `scbench_qa_chn.jsonl`：345M → 360M（应有 360623949）。
  - 从 hf-mirror `.../resolve/main/data/<task>.jsonl` 补全，其余 10 个文件大小核对无误。

### 3 个代码小改（RocketKV 代码，本地 `repos/RocketKV` 改后 tar 上传）
1. `config/pipeline_config/{longbench,scbench}/llama3.1-8b-instruct.json`：`model_name`/`tokenizer_name` → `/workspace/models/Llama-3.1-8B-Instruct`（本地模型，免 HF）。
2. `pipeline/{baseline,inf_stream_llm}/main.py`：注释 `login(token='')`（空 token 会卡/报错）。
3. 所有 `.sh` 脚本 CRLF→LF（Windows clone 的行尾，bash 报 `$'\r'`）。

## 四、运行配置

统一 env：`HF_ENDPOINT=https://hf-mirror.com`（`evaluate.load("rouge")` 等网络调用走镜像）+ `PATH` 指向 venv python。

| 任务 | 方法 | GPU | budget | 状态 |
|---|---|---|---|---|
| LongBench | baseline（full-KV） | 0 | — | 跑中（`expandable_segments:True`） |
| LongBench | rocket | 1 | 256 | 跑中 |
| LongBench | rocket | 5 | 512 | 跑中 |
| SCBench | baseline（full-KV） | 4 | — | 跑中（长任务 OOM） |
| SCBench | rocket | 6 | 1024 | 跑中（0 OOM） |
| SCBench | rocket_mt | 7 | 1024 | 跑中（长任务 OOM） |

已产出：LongBench 三路 narrativeqa 的 `raw_results.json`（评分 F1 验证通过）。

## 五、⚠️ 32GB 硬件 OOM 限制（关键发现，非 bug）

- **LongBench**：full-KV baseline 在 narrativeqa 长样本（~100K token）上曾 OOM，加 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 后扛过。
- **SCBench**：几乎每个任务都是长上下文，**full-KV baseline 和 RocketKV-MT 在 32GB 上 ~11/12 任务 OOM**（只完成短上下文的 `scbench_many_shot`）——无压缩/全保留 KV cache ≈16G + 模型 16G + 激活 >32G。论文在 H100(80G) 上跑，故无此问题。
- **RocketKV 常规（有逐层 eviction）不 OOM**：prefill 时每层立即把 KV 压到 budget，峰值 KV 内存有界。

**影响**：SCBench 的 baseline/rocket_mt 只能拿到短上下文任务（repoqa/qa/summary 等 ~9 任务）的部分结果，长任务（kv/prefix_suffix/vt）缺失。**后续选项**（待定）：① 换 H100；② 2-GPU `device_map="auto"` 扩到 64G（需确认 RocketKV 自定义 attention 是否支持多卡）；③ 截断 model_max_len（改变对比，不推荐）。

## 七、LongBench 结果（2026-10-19 早，已跑完）

**完美对齐论文 Table 2（Llama-3.1-8B-Instruct）**：

| 方法 | 我们 | 论文 Table 2 | Δ |
|---|---|---|---|
| full-KV（baseline） | **52.21** | 52.2 | +0.01 |
| rocket @256 | **51.25** | 51.1 | +0.15 |
| rocket @512 | **52.01** | 51.9 | +0.11 |

- 全部 ±0.15 内对齐，证明复现管线（Blackwell 环境 + 本地模型 + 评分链路）是忠实的。
- 关键结论复现：**RocketKV 在 LongBench 上 budget≥512 几乎不掉点**（52.21 → 52.01），256 也只掉 ~0.96，全面优于经典 eviction（阶段0 的 snapkv 44.49 / h2o 41.49 / streamingllm 39.48）。

## 八、SCBench 结果（2026-10-19 下午，已跑完）

**rocket-1024 完成 10/12 任务**（0 OOM；repoqa/repoqa_and_kv 评分失败，见下）：

| 类别 | 任务 | rocket@1024 |
|---|---|---|
| retr_string（长上下文检索） | scbench_kv | 10.8 |
| | scbench_prefix_suffix | 2.4 |
| | scbench_vt | 30.089 |
| | **retr_string 平均** | **14.43** |
| global | scbench_qa_eng | 16.23 |
| | scbench_qa_chn | 15.02 |
| | scbench_choice_eng | 54.13 |
| | scbench_many_shot | 65.56 |
| | scbench_summary | 29.98 |
| | scbench_mf | 10.33 |
| | scbench_summary_with_needles | 49.21 |
| | **global 平均** | **35.29** |
| retr_semantic | scbench_repoqa | N/A（评分失败） |
| multi_task | scbench_repoqa_and_kv | N/A（评分失败） |

- **正面复现核心结论**：RocketKV 常规（永久 eviction）在 **multi-turn 长上下文检索任务（retr_string）上严重掉点**（kv 10.8 / prefix_suffix 2.4 / vt 30.1，平均 14.43），这正是论文立论「永久 eviction 在多轮会 regret」的证据。
- **repoqa 评分失败已修**：根因是 `tree-sitter 0.26.0` 与 `tree_sitter_languages 1.10.2` 不兼容（`TypeError: __init__() takes exactly 1 argument (2 given)`），降级 `tree-sitter==0.21.3` 后 `get_parser` 正常。重跑 `compute_scores` 补写 `output_config.json`，summary 重新生成 → **完整 12/12，average 26.48 ≈ 论文 26.6**（repoqa 4.32 / repoqa_and_kv 3.27）。
- **baseline / rocket_mt**：只完成 `scbench_many_shot` 1 个任务，其余 11 任务 OOM（§五 硬件限制）。

## 九、待办（更新）

- [x] LongBench 16 数据集 × 3 方法 —— 完成，对齐论文。
- [x] SCBench rocket-1024 —— 完成 10/12（repoqa 评分失败待查）。
- [ ] 查 repoqa/repoqa_and_kv 评分失败根因（tree_sitter 代码评分器）。
- [ ] RULER（阶段1 通用 benchmark 的第二部分，未开始）。
- [ ] 决定 SCBench baseline/rocket_mt 长任务的处理方案。**已试 2-GPU `device_map="balanced"`：仍 OOM**（SCBench 自定义 eval `_decode` 手动维护 KV + `input_ids.cuda()` 与 device_map 多卡不兼容，内存不干净分散，GPU1 仍 30G+ 爆满）。剩余选项：H100 / 深度改 eval 支持多卡 / 截断重跑全部 3 方法。
