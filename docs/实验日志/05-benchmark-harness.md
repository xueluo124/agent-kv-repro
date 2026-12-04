# 阶段 05：Agent benchmark 复现 harness（本地搭好，待上传跑）

**日期**：2026-10-13
**状态**：✅ harness 代码写完 + 纯逻辑本地自测通过；⏳ 待上传服务器跑 GPU

---

## 一、做了什么

按「尽量还原论文（CommitKV arXiv:2608.07855）场景」的目标，自写了一套轻量 harness
（避开 SCBench/BFCL/τ²-bench 的 flash-attn / vllm / Py3.12 依赖），用本地 Qwen3-14B
跑论文的 agent benchmark，对比 **FullKV / SnapKV / CommitKV** 三种 KV 压缩。

代码在 `repos/commitkv/`：

| 文件 | 作用 | 能否本地测 |
|---|---|---|
| `commitkv.py` | CommitKV 纯算法（已有） | ✅ |
| `config.py` | 模型路径 / CommitKV 超参 / 预算 | ✅ |
| `segmentation.py` | event→page 切分 | ✅ |
| `kv_compress.py` | CommitKV 决策 / SnapKV / FullKV 接口 | ✅ |
| `tools.py` | ReAct 协议 + Action/Final Answer 解析 | ✅ |
| `eval.py` | 答案提取 + exact match（GPQA 字母 / MATH boxed / FRAMES 字符串） | ✅ |
| `benchmarks/` | gpqa / math500 / frames(baseline+socrates) / bamboogle / aime25 | ✅(逻辑) |
| `model.py` | Qwen3 加载 + 自研多轮生成循环 + attention 捕获 + KV eviction | ❌ 需 GPU |
| `agent.py` | ReAct 循环 + commit 边界追踪 + 压缩接入 | ❌ 需 GPU |
| `run.py` | CLI 入口 + 结果 JSON | ✅ |
| `smoke_test.py` | GPU 侧 wiring 验证 | ❌ 需 GPU |
| `tests/test_pure_logic.py` | 纯逻辑单测 | ✅ 已过 |

**纯逻辑本地已自测通过**（`python tests/test_pure_logic.py`）：
segmentation / eval / tools / commitkv_retire / snapkv_keep / **torch 删除效应 == numpy 逐字等价**。

---

## 二、关键设计（与论文对齐点 + 简化点）

**对齐**：
- CommitKV 超参全取论文 §4.1（W=8 / G=16 / η=0.125 / τ_use=0.05 / τ_dead=τ_joint=0.01 / ρ_use=0.75 / ρ_dead=0.25）。
- 双窗口删除效应：pre-commit（tool-call 结束前 W 步）vs post-commit（observation 后 W 步），
  删 page 后 renormalize attention 重算输出变化，跨 (layer, head) 取 max。
- 淘汰时「同一 token 下标同时作用到 K / V / 绝对位置」（RoPE 不漂移）。

**简化（v1，需在报告里写明）**：
1. 压缩 checkpoint 在 **turn 边界**，而非论文「每 128 token」。
2. CommitKV eviction **延迟一轮**（post-commit 效应要等下一轮首 W 步才测得）——等价于
   论文的 transition protection，只是粒度更粗。
3. FRAMES 文档用 MediaWiki 简介(explaintext) 而非全文，且 request_document 受 allowlist 限制。

---

## 三、上传 + 运行步骤

### 1) 上传代码到容器（体积 < 100KB，磁盘无压力）

```bash
# 本地（Windows）
scp -r -P 43060 "C:\Users\xule\Desktop\agent KV压缩\repos\commitkv" xule@hdssh01.casdao.com:/tmp/commitkv
```
或从 VSCode 拖进容器 `/workspace/commitkv`。最终容器内路径 `/workspace/commitkv`。

### 2) 装 datasets（用于兜底下载 benchmark 数据）+ requests（FRAMES 抓 wiki）

```bash
docker exec -it xule_kv bash
source /workspace/venv_qwen3/bin/activate
pip install datasets requests -i https://pypi.tuna.tsinghua.edu.cn/simple
export HF_ENDPOINT=https://hf-mirror.com
```

### 3) 下载 benchmark 数据（可选落盘为 JSONL，体积都很小）

```bash
cd /workspace/commitkv && mkdir -p data
python - <<'PY'
from datasets import load_dataset
load_dataset("Idavidrein/gpqa","gpqa_diamond",split="train").to_json("data/gpqa_diamond.jsonl")
load_dataset("HuggingFaceH4/MATH-500",split="test").to_json("data/math500.jsonl")
load_dataset("google/frames-benchmark",split="test").to_json("data/frames_test.jsonl")
print("done")
PY
```
> 不落盘也行：loader 会退回 `datasets.load_dataset` 直接拉。

### 4) 先跑 smoke test（验证模型层 wiring）

```bash
cd /workspace/commitkv
python smoke_test.py --model_path /workspace/Qwen3-14B
# 期望打印 SMOKE OK；若 no-op evict logits diff 过大 → 位置/evict 有 bug，先修再跑
```

### 5) 跑复现（推理类先出数，工具类后跑）

```bash
# 无工具推理类（最快出数，先验证 FullKV 精度基线，对照论文 Table1 Qwen3-14B FullKV≈50）
python run.py --method fullkv   --benchmark gpqa   --budget 4096 --max_samples 20 --data_dir data
python run.py --method fullkv   --benchmark math500 --budget 4096 --max_samples 20 --data_dir data
python run.py --method snapkv   --benchmark gpqa   --budget 4096 --max_samples 20 --data_dir data
python run.py --method commitkv --benchmark gpqa   --budget 4096 --max_samples 20 --data_dir data

# 工具类（FRAMES socrates，触发 commit 边界）
python run.py --method fullkv   --benchmark frames_socrates --budget 4096 --max_samples 20 --data_dir data
python run.py --method commitkv --benchmark frames_socrates --budget 2048 --max_samples 20 --data_dir data
```

输出：`results/{benchmark}_{method}_b{budget}.json`，含 accuracy / avg_peak_kv_len /
每样本 wall-clock + eviction 次数（对齐论文三大指标）。

### 6) 三档预算完整复现（论文 Table 1/2）

`--budget 2048 / 4096 / 8192` 各跑一遍，重点看 2048 下 CommitKV 是否像论文那样
把最强 baseline（SnapKV）甩开。

---

## 四、预期与验证

- **推理类**：FullKV 在 GPQA-Diamond 应显著高于随机（25%），若接近 0 → 生成/harness 有 bug，
  先 `--max_samples 5` 打印 `final_text` 检查。
- **FRAMES socrates**：CommitKV 应 ≥ SnapKV（论文核心结论「低注意力≠可安全淘汰」）。
- 显存：单卡 bf16 29.6G/32G 偏紧，若 OOM → `config.py` 改 `device_map="sequential"`
  或换双卡 / 8-bit（见工作台 Qwen3 备注）。

## 五、遗留 / 下一步

- [ ] 服务器 smoke test + 出第一组数字。
- [ ] 接 GAIA / ToolHop / xbench-DeepSearch（工具类补齐 8 个 benchmark）。
- [ ] 阶段 D：recoverable 扩展（dormant page 做成可恢复而非永久删除）。
