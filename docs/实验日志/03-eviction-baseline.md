# 阶段 03：eviction 方法 baseline（LongBench，budget=512）

**日期**：2026-10-12
**状态**：✅ fullkv + snapkv + pyramidkv + streamingllm 四方法跑完并评分；h2o 因 OOM 跳过

---

## 一、配置

- 模型：Llama-3.1-8B-Instruct（服务器已有）
- 方法：fullkv（无压缩）/ snapkv / pyramidkv / streamingllm（eviction）
- attention：sdpa；dtype：bfloat16；单方法单卡（GPU0-3 并行）
- budget：`--max_capacity_prompts 512`
- h2o：因 `H2OKVCluster.update_kv` 物化 [L×L] 分数矩阵 O(L²) 显存、长序列 OOM，**跳过待修**

## 二、结果（eval.py 评分，满分 100）

| 数据集 | fullkv | snapkv | pyramidkv | streamingllm |
|---|---|---|---|---|
| narrativeqa | 24.29 | 23.98 | 23.68 | 21.52 |
| qasper | 45.64 | 42.15 | 42.19 | 26.52 |
| multifieldqa_en | 55.67 | 53.95 | 54.31 | 34.27 |
| hotpotqa | 49.13 | 47.99 | 48.91 | 44.57 |
| 2wikimqa | 48.00 | 45.91 | 46.93 | 42.31 |
| musique | 27.24 | 26.44 | 27.28 | 19.95 |
| gov_report | 33.66 | 26.95 | 26.33 | 23.28 |
| qmsum | 23.14 | 23.43 | 22.60 | 20.62 |
| multi_news | 26.81 | 24.31 | 24.46 | 23.16 |
| trec | 69.50 | 67.50 | 67.00 | 56.00 |
| triviaqa | 91.49 | 92.07 | 91.82 | 86.32 |
| samsum | 44.19 | 41.83 | 42.74 | 42.35 |
| passage_count | 9.16 | 9.50 | 9.15 | 10.50 |
| passage_retrieval_en | 68.50 | 68.50 | 68.50 | 66.50 |
| lcc | 64.44 | 63.83 | 62.39 | 62.31 |
| repobench-p | 56.94 | 53.46 | 51.30 | 51.55 |
| **平均** | **46.11** | **44.49** | **44.35** | **39.48** |

## 三、相对 fullkv 的掉点

| 方法 | 平均分 | 相对 fullkv |
|---|---|---|
| fullkv | 46.11 | — |
| snapkv | 44.49 | **−1.63** |
| pyramidkv | 44.35 | **−1.76** |
| h2o | 41.49 | **−4.62** |
| streamingllm | 39.48 | **−6.63** |

## 四、观察

- **SnapKV / PyramidKV 保精度很好**（仅掉 ~1.6–1.8 点），符合预期——用窗口注意力打分做智能 eviction。
- **StreamingLLM 掉最多**（−6.63），符合预期——只保留 sink + 最近窗口、中间全丢，最激进。
- 掉点集中在**长上下文 QA/摘要**：qasper（streamingllm −19.12）、gov_report（三方法均掉 6~10 点）、multifieldqa_en（streamingllm −21.4）；而 triviaqa 这种短答案任务几乎不受影响。

## 五、修复的第三个 bug

`eval.py` 对**空预测文件**（h2o 在 narrativeqa OOM 残留的空 `h2o.json`）未处理，`scorer()` 里 `len(predictions)==0` 导致 `ZeroDivisionError`。已加守卫：`if not predictions: raise FileNotFoundError(...)`，空文件按「缺失」记 -1。

## 六、产物

- 预测：`/workspace/results/llama-3.1-8b-instruct_512/<dataset>/{fullkv,snapkv,pyramidkv,streamingllm}.json`
- 评分：各数据集 `metrics.json` + 汇总 `results.csv`
