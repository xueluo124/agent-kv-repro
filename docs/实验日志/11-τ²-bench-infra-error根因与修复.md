# 11 · τ²-bench infra error 根因定位与修复

**日期**：2026-10-16
**状态**：根因已定位、本地修复完成，待同步服务器 + 冒烟验证 + 重跑

---

## 一、现象

2026-10-15 深夜 τ²-bench airline 四方法重跑（none / agentkv-512 / rkv-512 / streamingllm-512，各 50 任务）跑完但**结果作废**：

| 方法 | 奖励 | Infra Error |
|---|---|---|
| none | 0.333 | 35/50 |
| rkv-512 | 0.471 | ~40+/50 |
| streamingllm-512 | 0.500 | ~40+/50 |
| agentkv-512 | Error 1 | — |

agent 侧 0 个 Agent Error（说明 agent 的 LLM 调用全部正常），错误集中在 **user simulator** 的 LLM 调用。

## 二、根因（与工作台此前的猜测不同）

此前猜测是「LiteLLM 把 `openai/qwen3-8b-minisglang` 当外部 OpenAI 路由、没走本地 minisgl」。**实际不是**——请求已经正确打到本地 Mini-SGLang，LiteLLM 那行 `LiteLLM.Info ... debug this error` 只是把引擎返回的 400 包装打印出来。

真实错误（抓自 `tau2_none_v3.log` 完整 traceback）：

```
litellm.BadRequestError: OpenAIException - Error code: 400 -
{'detail': "session 'tau2:4777f390-...:user' prompt must append to previous prompt"}
```

证据链：

1. **引擎的 session 续写校验**：`engine/python/minisgl/scheduler/session.py:126-132`，当同一 `session_id` 的新请求到来时，校验新 prompt 的 token 序列必须是旧序列的严格前缀（或新渲染文本 `rendered_text` 必须以旧 `full_text` 为前缀），否则抛 `SessionError: prompt must append to previous prompt`。
2. **user simulator 固定 session_id**：`tau2-bench/src/tau2/runner/build.py:389-393` 给 user 注入固定 `_tau2_session_id = "tau2:{simulation_id}:user"`。触发条件 `build.py:327-333`：`"minisglang" in llm.lower()`（user_llm 默认 `openai/qwen3-8b-minisglang`）。
3. **非追加的消息重建**：`user_simulator.py:232` 每轮调用 `generate(messages=state.system_messages + state.flip_roles(), ...)`，`flip_roles()`（`user_simulator_base.py:62`）每轮**重新构建**消息列表，且会丢弃/变换部分消息（如非 tool-call 的 assistant 消息才保留），导致每轮渲染出的 prompt 文本不是上一轮的严格前缀。
4. **agent 为何正常**：agent 的消息是追加式（每轮 append 到同一对话），所以 session 续写校验通过 → 0 个 Agent Error。

结论：**是 user simulator 的非追加消息渲染 + Mini-SGLang 的 append-only session 校验冲突**，不是网络/路由/并发问题。

## 三、修法

user simulator 每轮换一个全新 `session_id`，等价于每次 fresh prefill（引擎对未见过的 session_id 走全新 prefill，不做续写校验）。实验只测 agent 模型的 KV 淘汰，user simulator 的 KV 复用无关紧要；代价是它每轮多一次短 prompt 的 prefill（8B、~1-2k token，可忽略）。

改动文件：`tau2-bench/src/tau2/user/user_simulator.py`
- `_generate_next_message` 在 `generate()` 返回后调用 `self._rotate_llm_session()`。
- 新增 `_rotate_llm_session()`：先 `close_llm_session()` 关掉刚用过的 session（引擎释放其 KV），再把 `_tau2_session_id` 换成 `{base}#{turn}`。

只对 `_tau2_session_id` 存在的场景生效（非 minisglang 模型不受影响）。

## 四、验证与重跑计划

1. 同步修改后的 `user_simulator.py` 到服务器（SFTP 属主坑 → 传 `.new` + `docker exec` root `cp`）。
2. 冒烟：`--num-tasks 2` 跑 airline，确认 0 个 infra error、user simulator 正常应答。
3. 通过后四方法过夜全跑（none / agentkv-512 / rkv-512 / streamingllm-512，GPU 0/1/4/5）。

## 五、冒烟结果（2026-10-16，`--num-tasks 2`，none 方法，GPU0）

- ✅ **「must append」已消除**：0 次 `prompt must append` / Infra Error，user simulator 多轮对话正常。
- ✅ **最终 reward=1.0 / 1.0**（两个 airline 任务满分），agent 完成 booking 任务。
- ⚠️ **新发现一个瞬时竞态**：`session '...:user#1#2#3' already has a running request`，每任务 ~turn5（~14min）发生一次。根因：**LiteLLM `num_retries=3` 超时重试**——user simulator 的短请求被慢的 full-KV「none」agent 解码阻塞（引擎 scheduler 单线程），LiteLLM 超时后重发同一 session_id，原 session 仍 RUNNING → 引擎拒绝（引擎日志可见同一 session_id 连续 4 次 400）。**task 级 retry（换新 simulation_id）自动恢复**，不丢正确性，仅多 ~25% 时间。faster 方法（agentkv/rkv/streamingllm，有淘汰、context 有界）不会触发。
- 结论：修复有效，可全量重跑；「already running」是 none 方法固有慢 + LiteLLM 重试的次要问题，不影响最终 reward。

## 六、全量重跑结果（2026-10-16 11:53 启动，16 并发）

| 方法 | 平均 reward | Infra Error | Agent/User Error | 有效性 |
|---|---|---|---|---|
| none | 0.3125 | **34** | 0 / 0 | ❌ 无效（68% infra err）|
| **agentkv-512** | **0.2083** | 2 | 0 / 0 | ✅ 有效 |
| **rkv-512** | **0.4167** | 2 | 0 / 0 | ✅ 有效 |
| streamingllm-512 | 0.0000 | **25** | 0 / 0 | ❌ 无效（50% infra err）|

**对比上一轮作废结果**：none 0.333 / rkv 0.471 / streamingllm 0.500 / agentkv（Error 1），且四路 Infra Error 33~48/50。

**⚠️ 16 并发暴露引擎三类并发缺陷**（agentkv/rkv 因方法快逃过，none/streamingllm 被打爆）：

| 错误类型 | none | streamingllm | 说明 |
|---|---|---|---|
| `already has a running request` | 118 | 39 | LiteLLM `num_retries=3` 超时重发同一 session_id |
| `prompt must append` | 25 | 10 | rotate 修复减轻但未根除；**agent 会话也出现**（并发下 timeout 重试触发）|
| `No free request table slots` | — | **108** | 引擎请求表（`max_running_requests=16`）被 16 并发任务打满 |

**结论**：Mini-SGLang 引擎（session-only + 单线程 scheduler + 16 槽请求表）扛不住 16 并发 agent+user 请求压力，慢方法（none 全 KV）与 streamingllm 尤甚。rotate 修复对快方法（agentkv/rkv）足够，对慢方法不够。

**下一步**：none / streamingllm 需**降并发重跑**（`--parallel-sequences 16→4` 或 8，并给 user simulator 关 `num_retries`）拿到干净结果；agentkv/rkv 结果已有效可引用。


