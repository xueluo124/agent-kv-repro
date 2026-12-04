# 15 · EpiCache 阶段2（LongConvQA 复现）

**日期**：2026-10-20
**状态**：环境跑通，LoCoMo 复现运行中

---

## 一、目标

复现 EpiCache（Apple，ICML 2026）——免训练 episodic KV 压缩，面向长对话问答（LongMemEval/RealTalk/LoCoMo）。核心三件套：block prefill（峰值内存封顶）+ episodic clustering（语义分片）+ sensitivity-aware budget（逐层预算）。

## 二、Blackwell 环境适配

| 组件 | 原锁定 | 问题 | 改用 |
|---|---|---|---|
| torch | 2.3.0 | 不支持 sm_120 | 复用 base torch 2.7.0（`--system-site-packages`） |
| flash-attn | 2.7.4.post1 | 无 sm_120 预编译 | 源码编译（`FLASH_ATTN_CUDA_ARCHS=120`） |
| 自定义 kernel | sm_80 硬编码 | 不支持 Blackwell | build.py 改 `compute_120,code=sm_120` |
| numpy | 1.26.4（pin） | pyarrow 26 需 numpy 2.0 | 降级 datasets 2.21.0 + pyarrow 15.0.2 |

- **venv**：`/root/epicache/venv`（放 overlay，因 `/data` 100% 满）。
- **自定义 kernel** `tiny_api_cuda`（`update_flatten_view`）：编译通过，import 需 `LD_LIBRARY_PATH=/opt/conda/lib/python3.11/site-packages/torch/lib`。

## 三、数据

- **LoCoMo**：`locomo10.json`（2.8M，10 对话，GitHub snap-research/locomo）→ `convert_locomo.py` → `locomo_preprocessed.pt`（context 74K tokens）。
- **RealTalk**：10 个 `Chat_*.json`（GitHub danny911kr/REALTALK，本地合并成 `realtalk10.json`）→ `realtalk_preprocessed.pt`（context 104K tokens）。
- convert 脚本 tokenizer 硬编码 HF 名 → 改本地 `/workspace/models/Qwen2.5-7B-Instruct`。

## 四、运行配置

```bash
cd /root/epicache && LD_LIBRARY_PATH=.../torch/lib HF_ENDPOINT=https://hf-mirror.com CUDA_VISIBLE_DEVICES=0 \
  python -B run_epicache.py --model /workspace/models/Qwen2.5-7B-Instruct --data locomo \
  --embedding_type sentence --level pair --kv_budget 4000 --prefill_chunk_size 512 \
  --scoring_method clustering --n_cluster 4 --n_medoid 8 --conv_window 4 --verbose
```

- 模型 Qwen2.5-7B（bf16）、MiniLM embedding、budget 4K（~5-6× 压缩）、uniform allocation（score_path=None）。
- 当前跑 LoCoMo；RealTalk 待跑。

## 五、结果（2026-10-20）

### LoCoMo（Qwen2.5-7B，MiniLM embedding，M=4K，pair 分配）

**Overall Average F1 = 0.2684（1540 题）**

| 题型 | F1 | 题数 |
|---|---|---|
| Type 1 | 0.2711 | 282 |
| Type 2 | 0.2015 | 321 |
| Type 3 | 0.1269 | 96 |
| Type 4 | 0.3092 | 841 |

### RealTalk（Qwen2.5-7B，MiniLM embedding，M=4K，pair 分配）

**Overall Average F1 = 0.1642（728 题）**

| 题型 | F1 | 题数 |
|---|---|---|
| Type 1 | 0.1627 | 301 |
| Type 2 | 0.1785 | 319 |
| Type 3 | 0.1264 | 108 |

- 管线全通：聚类（10 对话→4 episodes）→ episodic KV prefill → query 匹配 → 解码，每个 benchmark ~12 分钟。
- 注1：论文 v4 主数字是 Qwen3-4B/8B，这里是 Qwen2.5-7B（仓库默认脚本模型），数字不可直接对齐，但**方法复现成立**（episodic clustering + block prefill + 压缩均跑通）。
- 注2：RealTalk 官方指标是 GPT 评分，这里 F1 0.1642 是 run_epicache.py 内部 F1 代理分；GPT 评分需 run_gpt_eval.py + API key（未跑）。

## 六、待办

- [ ] RealTalk GPT 评分（run_gpt_eval.py，需 API key，可选）。
- [ ] 可选：sensitivity-aware allocation（需 BookSum 逐层 profile）；LongMemEval（需下载数据）。
- [ ] 与论文对齐后，EpiCache 的「不可恢复」局限正好作为 recoverable 方向的对照（见 02-EpiCache.md §7）。
