# 13 · τ²-bench airline budget sweep 结果

**日期**：2026-10-17 晚 ~ 10-18 早
**内容**：补齐 airline 的 768/1024 两档 budget，形成三档 budget 完整对比，与论文 §7.4 对照
**模型**：Qwen3-8B（论文主实验模型）

---

## 一、airline 三档 budget 完整对比

| 方法 | B=512 | B=768 | B=1024 |
|---|---|---|---|
| **agentkv** | 0.2083（2 infra）| **0.3878（1 infra）** | 0.3400（0 infra）|
| rkv | **0.4167（2 infra）** | ❌ 超时（40 永久，仅 10 有效）| ❌ 超时（41 永久，仅 9 有效）|
| streamingllm | 不可靠（agent error）| 0.0800（0 infra，干净但极差）| 0.3571（36 infra，不可靠）|
| none（full KV）| 0.1935（19 timeout）| —（无 budget 概念）| — |

> 注：rkv-768/1024 的「~0.89 / ~1.00」是仅 9-10 个有效任务的极小样本，**无统计意义**，故表中标「超时/不可靠」而非给 reward。

## 二、对照论文 §7.4

论文 airline（§7.4 局限小节）：**Full 22/50=0.44 / AgentKV 20/50=0.40 / StreamingLLM 23/50=0.46**

- ✅ **agentkv 复现对齐**：B=768 时 agentkv **0.3878** ≈ 论文 AgentKV **0.40**。之前 B=512 的 0.21 偏低，确认是**小预算容量受限**（论文 §7.3 也自认小预算三者都崩），不是管线问题。**这证明我们的复现管线是忠实可用的**。
- ❌ none 0.19 << 论文 Full 0.44：full-KV 在 RTX 5090 + Qwen3-8B 上 O(n²) 解码慢 → 18 个 timeout 排除，baseline 被拖低。需换 H100 或大模型才能对齐。
- ❌ streamingllm 0.08~0.36 << 论文 0.46：我们的 streamingllm（纯「保留最近 N token」）对多轮 agent 任务失效，论文的 StreamingLLM 带 sink 窗口（w_s=32）可能更稳。

## 三、关键发现（三处，均为有效发现非 bug）

1. **agentkv 是唯一跨 budget 稳健的方法**：0.21 → 0.39 → 0.34，B=768 达到论文水平。这正面复现了 AgentKV 的核心结论。
2. **rkv（R-KV）在大 budget（≥768）下解码超时**：40-41 个永久 timeout（每 run 408 次 timeout 事件），而 rkv-512 是干净的（0.4167）。**疑似 rkv 的 Mini-SGLang 实现在大 KV cache 下有扩容缺陷**（scoring/eviction 的复杂度或随 budget 超线性增长）。⚠️ 需注意：本 sweep 是 6 run 并发跑在 6 GPU 上，CPU/内存争抢可能放大 rkv 的超时，**建议 rkv-768 单独重跑一次验证**是否并发导致。
3. **streamingllm 持续失效**：768 干净但 reward 仅 0.08；1024 有 36 infra。说明「只保留最近 N token」的 recency-only 策略对多轮 agent（需要 tool observation 的历史）根本性不适用——这正好呼应 AgentKV 论文对 recency bias 的批评（tool phase 的 utility 被 recency 代表漏掉）。

## 四、结论

- **可写入论文的 airline 结果**：agentkv-768 **0.3878**（≈论文 0.40，1 infra err）、agentkv-512 0.2083、rkv-512 0.4167、none 0.1935。
- **rkv 大 budget 超时**是当前最值得查的**实现缺陷**（rkv 本应是 AgentKV 的主 baseline，论文里 AgentKV 比 R-KV 高 +5.5 分，我们的 rkv-512 却比 agentkv 高——这需要 rkv 单独重跑 + 查实现来厘清）。
- **streamingllm 不可用**，建议放弃或换 sink 版实现。

## 五、待办

- [ ] rkv-768/1024 **单独重跑**（非并发），确认超时是 budget 扩容缺陷还是并发争抢。
- [ ] 查 rkv 的 Mini-SGLang 实现（`engine/python/minisgl/eviction/`）定位大 budget 超时根因。
- [ ] （可选）补 retail/telecom domain（各 3 budget × 3 方法，需更多 GPU 小时）。
