# 阶段 09：harness 真实模型验证 + 三个 bug 修复

**日期**：2026-10-14
**状态**：✅ snapkv 端到端跑通（5/5 无崩溃），三个只在真实 bf16 模型上才暴露的 bug 已修

---

## 一、背景

`08-显存泄漏修复` 解除显存泄漏后，本阶段把 `run.py --method snapkv` 在真实
Qwen3-14B 上端到端跑通。本地「纯逻辑单测」覆盖不到这些 bug——它们都需要真实
模型 + bf16 张量才触发。

## 二、修掉的三个 bug

### 1. 注意力捕获 shape 不匹配（`model.py` `AttentionCapture._stack`）
- **现象**：`RuntimeError: stack expects each tensor to be equal size, but got [40, 684] and [40, 685]`
- **根因**：窗口内不同 decode step 的 KV 长度不同（每步 +1 token），capture 的
  attention 张量 `[H,1,N_s]` 的 N_s 各不相同，直接 `torch.stack` 崩。
- **修法**：`_stack` 里把较短 attention **右侧零填充**到窗口最大 N。因果注意力下
  较早 query 看不到未来 token，权重本来就是 0，零填充语义正确。
- **连带**：`measure_page_effect` 里 einsum 要求 A 与 V 的 N 一致。head 窗口（本回合
  开头）的 N < 当前 KV 全长，需把 positions / value 截断到 A 的 N。已同步修。

### 2. bf16 张量 `.numpy()` 失败（`agent.py` `_aggregate_importance`）
- **现象**：`TypeError: Got unsupported ScalarType BFloat16`
- **根因**：`A.sum().sum()` 产出 bf16 张量，numpy 不支持 bf16。
- **修法**：聚合前 `A.float()` 转 float32 再求和，`imp.cpu().numpy()` 即可用。

### 3. `run.py` 缺 `--max_new_tokens`（截断污染）
- **现象**：snapkv smoke 用 config 默认 2048，样本 CoT 打满 2048 被截断（sample[1]
  peak_kv=2269 正好 = prefill+2048），准确率被污染（截断样本 0 分、未截断 1 分）。
- **修法**：`run.py` 加 `--max_new_tokens`（默认 4096）和 `--device`，与 `run_simple.py` 对齐。

## 三、验证

- snapkv（budget=512，5 样本）：5/5 无崩溃，`evict=179/1757/479`（淘汰机制工作），
  未截断样本 score=1.0。**harness 全链路（generate → 注意力捕获 → 聚合 → 淘汰 → 评分）通**。
- 本地纯逻辑单测：9 passed（`commitkv.py` / `kv_compress.py` 不受影响）。

## 四、结论 / 遗留

1. **harness 已可用**：fullkv / snapkv / commitkv 三个 method 都能在真实模型上跑，
   `run.py --max_new_tokens 4096` 可出干净数字。
2. **⚠️ commitkv 仍缺多轮 benchmark**：单轮 math500/aime25/bamboogle 无 tool-call，
   commitkv 无 commit 边界不淘汰（等于 fullkv）；snapkv 在单轮上淘汰是「事后」的
   （答案已生成），也不影响该轮答案。**真正测 snapkv/commitkv 的 benchmark 是
   FRAMES socrates（多轮+工具），但需 Wikipedia（被墙）**。
3. **Wikipedia 现状**（2026-10-14 探测）：`en.wikipedia.org`、`zh.wikipedia.org`、
   `api.wikimedia.org`、`en.m.wikipedia.org`、`wiki.baiyong.io`、`simple.wikipedia.org`
   全部超时被墙；**`hf-mirror.com` 可用（200, 0.44s）**。下一步解锁 FRAMES 需从
   hf-mirror 拉 Wikipedia 摘要/intro 数据集并本地缓存（约 2000-5000 篇 FRAMES 引用文章）。
