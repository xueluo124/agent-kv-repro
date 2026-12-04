# 阶段 06：FullKV 基线过夜跑 + 服务器踩坑记录

**日期**：2026-10-13 深夜
**状态**：⏳ MATH-500 FullKV 500 样本过夜运行中（单卡 GPU0，~29 tok/s）

---

## 一、本次做了什么

1. **打通服务器直连**：用 paramiko 写 SSH 助手（`.claude/ssh_helper.py`），绕开 VSCode，
   直接 `ssh hdssh01.casdao.com:43060`（账号 xule）→ `docker exec xule_kv`。注意：
   - SFTP 上传目标必须是**宿主机路径** `/data/xule/kv_workspace/...`（容器内是 `/workspace/...`）。
   - Git Bash 会把 `/data/...` 参数自动转成 Windows 路径，必须加 `MSYS_NO_PATHCONV=1`。
2. **上传 harness**：`repos/commitkv/` → `/workspace/commitkv/`（248K）。
3. **下数据**：MATH-500（446KB，OK）、FRAMES test.tsv（484KB，已转 JSONL 824 行）。**GPQA 被 gated（403）**，需 HF token，跳过。
4. **踩坑 + 修模型加载**（详见下节），最终**单卡 GPU0 跑通 FullKV**。
5. 启动 **MATH-500 FullKV 500 样本过夜跑**。

## 二、关键踩坑（都解决了 / 部分遗留）

### 1. Qwen3-14B 是 14.7B 参数（bf16 ≈ 29.4G），单卡 32G 勉强
- 双卡 `device_map="auto"` 能加载（每卡 14.7G），但**每次 forward 都跨 GPU 边界通信**，
  生成只有 ~12 tok/s（2 卡跑了 10 样本要 8 分钟）。
- **单卡 `device_map="cuda:0"` 能跑**（加载 29.54G，剩 ~1.8G 余量），**29 tok/s**，快 2.4 倍。
  → 过夜用单卡。

### 2. transformers 5.19 的 `caching_allocator_warmup` 会 OOM
- 加载时它在单卡预分配 ~14.7G 缓冲「预热 CUDA 分配器」，共享服务器上 GPU 一被他人占用就 OOM。
- **修法**：加载前 monkey-patch 掉（见 `model.py` / `run_simple.py` 里的 `_mu.caching_allocator_warmup = lambda ...: None`）。

### 3. 自定义 decode 循环有显存泄漏（遗留，需修）
- `model.py` 的 `prefill`/`decode_step`（显式 `position_ids` + 反复 forward）在 transformers 5.19
  + device_map 下**每步泄漏 ~80MB**，长生成必 OOM。
- **FullKV 已用 `model.generate()` 标准路径绕开**（`run_simple.py`），无泄漏。
- **snapkv / commitkv 仍需修这个泄漏**才能接（它们在 commit 边界要捕获 attention + evict，
  必须用自定义循环）。

### 4. FRAMES 需要 Wikipedia（被墙）
- `en.wikipedia.org` 超时（ReadTimeout），FRAMES 的 request_document 工具取不到文档。
- 需镜像/代理或预下载 wiki 内容，**待定**。

### 5. GPQA gated
- `Idavidrein/gpqa` 是 gated 数据集（403），需 HF token。用其它镜像或无 gate 副本，**待定**。

## 三、过夜任务

```bash
# 已启动（nohup，单卡 GPU0，unbuffered）
cd /workspace/commitkv
python -u run_simple.py --benchmark math500 --max_samples 500 --data_dir data \
  > results/overnight_fullkv.log 2>&1 &
```

- 预期 ~3-4 小时（500 样本 × ~24s），早上看 `results/math500_fullkv_simple.json`。
- 评测：`eval.py` 的 `score_math`（提取 `\boxed{...}` 精确匹配），复用 `benchmarks/math500.py`。

## 四、明早要做的

- [ ] 看 MATH-500 FullKV 准确率（对照论文 Qwen3-14B FullKV ≈ 50.62 是 8-benchmark 平均，MATH-500 单独应 ~70-80%）。
- [ ] 若准确率异常低 → 检查 eval 抽取（模型输出 CoT + `\boxed{}`，可能中间步骤 boxed 干扰）。
- [ ] 修自定义循环显存泄漏（接 snapkv/commitkv）。
- [ ] FRAMES：找 Wikipedia 镜像 / 预下载 wiki 内容。
- [ ] GPQA：找无 gate 副本或申请 HF token。

## 五、遗留临时文件（清理时可删，都是本次会话产物）

`/workspace/` 下：`probe_cache.py`、`download_data.py`、`convert_frames.py`、
`mem_debug*.py`、`mem_gen.py`、`test_single.py`；`/workspace/commitkv/data/frames_test.tsv`（已转 JSONL）。
