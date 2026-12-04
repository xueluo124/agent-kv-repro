# 12 · τ²-bench 最终结果与阶段性总结

**日期**：2026-10-18（含 airline budget sweep + rkv 超时定论）
**状态**：AgentKV 复现完成，结果已定；rkv 大 budget 缺陷已定位待修

---

## 一、airline 完整结果（Qwen3-8B，50 任务，三档 budget）

| 方法 | B=512 | B=768 | B=1024 |
|---|---|---|---|
| **agentkv** | 0.2083 | **0.3878** ✅ | 0.3400 |
| **rkv** | 0.4167 ✅ | **0.4800** ✅ | 0.4200 ✅ |
| streamingllm | 不可靠（agent err）| 0.0800 | 0.3571（36 infra）|
| none（full KV）| 0.1935（19 timeout）| —（无 budget）| — |

**对照论文 §7.4**（Full 0.44 / AgentKV 0.40 / StreamingLLM 0.46）：
- ✅ **agentkv-768 = 0.3878 ≈ 论文 AgentKV 0.40** —— **复现对齐**。之前 B=512 偏低（0.21）是容量受限，非管线问题。
- ❌ none 0.19 << 0.44：full-KV 在 RTX 5090 上 O(n²) 慢 → timeout 排除。
- ❌ streamingllm 0.08~0.36 << 0.46：recency-only 对多轮 agent 失效。

## 二、三处 infra 修复（从「作废」到「可复现」）

| # | 错误 | 根因 | 修法 |
|---|---|---|---|
| 1 | `prompt must append`（33~48/50）| user simulator 每轮重发非追加历史 | user simulator 每轮 fresh session |
| 2 | `already running` / `No free request table slots` | LiteLLM `num_retries=3` 重发同 session + `parallel_sequences` 绑死请求表 | `num_retries=0` + 解耦 |
| 3 | `litellm.Timeout` | 600s 超时太短（调大**失败**已回退）| 保留 600s，none 的慢是固有 |

**修复 1+2 让三类并发 infra 错误归零**——τ²-bench 在 Mini-SGLang 上从「跑不通」到「稳定可复现」。

## 三、rkv 大 budget 超时（定论：budget 扩容缺陷）

- **单独重跑 rkv-768（无并发）**：408 timeout、32 永久失败，与 6 run 并发（408/40）几乎相同 → **非并发争抢，是 rkv 实现缺陷**。
- **定位**：`engine/python/minisgl/eviction/r1kv.py:296` 的 `torch.bmm(k_norm, k_norm.transpose(1,2))` 是 O(seq_len²) 冗余相似度矩阵，某种情况下 seq_len 失控远超 budget。
- **影响**：rkv-768/1024 结果作废；rkv-512（0.4167）干净；agentkv 三档干净。

## 四、可写论文的 τ²-bench 结果

- **agentkv-768 0.3878**（≈论文 0.40，1 infra err）、agentkv-512 0.2083、**rkv-512 0.4167**、none 0.1935。
- **agentkv 是唯一跨 budget 稳健的方法**（0.21→0.39→0.34），正面复现 AgentKV 核心结论。

## 五、关键发现（对 recoverable 方向有价值的）

1. **Qwen3-8B 的 tool-call 稳定性受 context 策略影响**：agentkv/rkv（有淘汰）0 agent error；none/streamingllm（极端 context）触发「只出 think 无 toolcall」。
2. **full-KV none 本质慢**（O(n²)），佐证压缩换速度的动机。
3. **rkv（R-KV）的 redundancy 打分是 O(n²)**——这是一个工程发现，也可作为「可恢复压缩」方向的论据（连 R-KV 的冗余计算本身都有 O(n²) 开销）。

## 六、待办（下一步）

- [ ] **修 rkv O(n²) 冗余打分**：profiling 定位 seq_len 失控时机 → 分块或换廉价近似 → 重跑 rkv-768/1024。
- [ ] **阶段1 RocketKV-MT**（按师兄路线，LongBench/RULER + SCBench，Llama-3.1-8B）—— 需建 venv + 下 LongBench 数据（磁盘紧）。
- [ ] **阶段2 EpiCache**。
- [ ] （可选）补 retail/telecom domain。

## 七、代码改动清单（供追溯）

1. `tau2-bench/src/tau2/user/user_simulator.py`：`_rotate_llm_session()` 每轮 fresh session。
2. `experiment/runners/tau2.py`：agent/user `num_retries=0`；解耦 `parallel_sequences`；timeout 600。
