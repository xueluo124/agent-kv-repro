# 阶段 02：fullkv 全量 baseline（LongBench）

**日期**：2026-10-12
**状态**：✅ fullkv 全 16 数据集跑完并评分，平均 46.11

---

## 一、配置

- 模型：`/workspace/models/Llama-3.1-8B-Instruct`（服务器已有，免下载）
- 方法：`fullkv`（无压缩参考基线）
- attention：`sdpa`（免 flash-attn 编译）
- dtype：`bfloat16`；单卡 GPU0
- budget：`--max_capacity_prompts 512`（对 fullkv 无压缩效果，仅占位）
- 耗时：约 2 小时（16 数据集）

## 二、结果（eval.py 评分，满分 100）

| 数据集 | fullkv |
|---|---|
| narrativeqa | 24.29 |
| qasper | 45.64 |
| multifieldqa_en | 55.67 |
| hotpotqa | 49.13 |
| 2wikimqa | 48.00 |
| musique | 27.24 |
| gov_report | 33.66 |
| qmsum | 23.14 |
| multi_news | 26.81 |
| trec | 69.50 |
| triviaqa | 91.49 |
| samsum | 44.19 |
| passage_count | 9.16 |
| passage_retrieval_en | 68.50 |
| lcc | 64.44 |
| repobench-p | 56.94 |
| **平均** | **46.11** |

## 三、修复的第二个 bug

`eval.py:115` 原按 `{method}.json`（大写 `FullKV.json`）找文件，但 `run_longbench.py` 写的是小写 `fullkv.json`，会导致全记 -1。已改为 `{method.lower()}.json`。

## 四、产物位置

- 预测：`/workspace/results/llama-3.1-8b-instruct_512/<dataset>/fullkv.json`
- 评分：各数据集 `metrics.json` + 汇总 `results.csv`

## 五、下一步

- [ ] 跑 h2o / snapkv / pyramidkv / streamingllm 四个 eviction 方法（同命令换 `--method`，可多卡并行）。
- [ ] 对比「fullkv vs 各压缩方法」在 budget=512 下的掉点情况。
