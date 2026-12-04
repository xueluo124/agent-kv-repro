# 阶段 10：模型切换 Qwen3-8B + AgentKV 算法级复现

**日期**：2026-10-14（深夜自主推进）
**状态**：✅ 8B 就位 + harness 验证通过 + AgentKV 代码完成；⚠️ 评测待多轮 benchmark

---

## 一、做了什么

### 1. 模型切换 Qwen3-14B → Qwen3-8B
- 删 14B（28G，已取得用户确认）→ 从 hf-mirror 下 Qwen3-8B（16G，5 分片）。
- 原因：8B 是 AgentKV/EpiCache 论文的共同模型，且 16G 单卡余量充裕（vs 14B 的 29.4G 仅 1.8G 余量）。
- 踩坑：`huggingface_hub` 走 httpx2 的解压 bug（`TypeError: process() takes no keyword arguments`），改用 `requests + Accept-Encoding: identity` 下载解决（同 SCBench 的「curl 绕开 httpx2」套路）。
- 8B 架构：36 层 / 32 头 / 8 kv 头 / hidden 4096（vs 14B 的 40/40/8/5120），harness 按 config 动态读取自动适配。

### 2. harness 在 8B 上验证
- `smoke_test.py` 全过：位置追踪、no-op evict logits diff=0.00e+00、真实 evict 后可继续生成。
- fullkv / snapkv / agentkv 三个 method 都跑通（不崩溃），evict 正确（budget=2048 下长 CoT 样本 evict=2269）。

### 3. AgentKV 算法级复现（「先易后难」第一步，最重要论文）
- 新增 `agentkv.py`：`detect_decode_phase`（ReAct 文本 → think/act 四 phase）+ `PhaseCapture`（四路 FIFO buffer，每 phase 容量 q/4）+ `agentkv_importance`/`agentkv_keep`。
- 改 `model.py`：`decode_step`/`prefill`/`generate_turn` 支持 phase 捕获（decode 按 think/act，prefill 按 others/tool）。
- 改 `agent.py`：`run_agent` 加 `agentkv` method——PhaseCapture 跨轮持久，turn 结束按四 phase 并集打分淘汰。
- 纯逻辑单测通过（phase 检测 + 四路 buffer 对齐 padding）。

## 二、发现并修复的两个 bug

1. **`_stop_fn` 过早停止**：模型输出 "Final Answer: $\"（LaTeX 刚开头）时 `parse_final_answer` 就匹配了 "$\\"，答案被掐断。修法：含 `\boxed{` 必须等它闭合才算完整；内容以 `$`/`\` 结尾视为残缺继续等。
2. **`_has_complete_boxed` depth 起始错误**：marker `\boxed{` 已含开括号 `{`，depth 应从 1 起（原写 0，第一个 `}` 推到 -1 永不闭合）。

## 三、关键结论（重要）

**ReAct harness（run.py）不是给单轮 math500 用的。**
- Qwen3-8B 是 thinking 模型，输出 `<think>...</think>` + 推理；在 ReAct 提示词（工具说明 + "Final Answer:"）下，单轮数学会陷入长推理，甚至 "Final Answer: $" 处自己吐 EOS（残缺答案）。
- 对照：`run_simple.py`（简单 prompt + `\boxed{}` 提取）样本 0 得 **score=1.0**，证明模型本身能做数学、`\boxed{}` 提取正常。
- 所以 math500 单轮的 ReAct accuracy=0.0 是「harness 与 benchmark 不匹配」，不是模型或 harness 的 bug。

**AgentKV（以及 snapkv/commitkv）的真正评测必须用多轮 agent benchmark。**
- 单轮 math500 无 tool-call，无 phase 切换，phase-aware 退化、无法体现 AgentKV 的价值。
- 多轮 benchmark（FRAMES socrates）需 Wikipedia（被墙），是当前**唯一的关键阻塞**。

## 四、下一步（按计划）

1. **解锁 FRAMES**：从 hf-mirror 拉 Wikipedia intro、本地缓存（~2000-5000 篇，仅 ~10-25MB），跑 `frames_socrates` 多轮评测。
2. 在 FRAMES 上跑 fullkv / snapkv / agentkv 对比，验证「phase-aware vs recency」的核心结论。
3. 之后按「先易后难」：EpiCache → RocketKV。
