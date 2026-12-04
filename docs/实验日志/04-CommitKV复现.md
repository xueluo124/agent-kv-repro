# 阶段 04：CommitKV 复现（Qwen3-14B）

**日期**：2026-10-13
**状态**：✅ 核心算法 + 真实模型信号 + 小规模定量验证完成；待接完整 benchmark

---

## 一、做了什么

1. **阶段 A 核心算法**：`repos/commitkv/commitkv.py` 实现删除效应 + 双窗口生命周期分类 + joint validation，合成数据验证通过（区分 completion vs dormant）。
2. **阶段 B 接真实模型**：Qwen3-14B（28.9G，ModelScope 下载）+ `venv_qwen3`（transformers 5.19.0，因 Qwen3 需 ≥4.51）。hook v_proj 拿 value、eager attention 拿权重，在 ReAct 轨迹 commit 边界算删除效应——工具调用段稳定复现 high→low（completion 信号）。
3. **阶段 C 小规模定量**：手写 3 轮 revisit 轨迹（北京→上海→回北京，制造 dormant page），对比 CommitKV vs 朴素「低注意力」淘汰。

## 二、关键结果

| 淘汰策略 | 淘汰页数 | 总输出影响（Σ D_post） |
|---|---|---|
| CommitKV（completion：高 D_pre+低 D_post） | 3 | **0.919** |
| 朴素法（低 D_pre） | 5 | **3.079**（3.3×） |

**核心结论**：`低注意力 ≠ 可安全淘汰`。朴素法误删 dormant 页（如 turn0 推理 D_pre=0.901 但 D_post=0.832），CommitKV 靠 commit transition 双窗口信号准确锁定 completion 页。

## 三、技术要点

- Qwen3 命名不带 `-Instruct` 后缀（`Qwen/Qwen3-14B` 即对话版）。
- Qwen3 需 transformers ≥4.51（我们用了 5.19.0，独立 venv 复用 base torch）。
- SDPA 不产出 attention 权重，需 `attn_implementation="eager"`。
- 删除效应 D(page) = max_q ‖O−O_del‖/‖O‖，删 page 后 renormalize attention 重算输出。

## 四、磁盘处理

Qwen3 下载 28.9G 填满 /data。已清理自有冗余：`qwen3_download.log`、临时脚本、`KVCache-Factory/data/`（910M，本地有副本），腾出 913M。

## 五、下一步

- [ ] 接 FRAMES/GAIA/BFCL 公开 benchmark（需下数据 + 写 tool-call 评测 harness）。
- [ ] 阶段 D：recoverable 扩展（dormant page 做成可恢复而非永久删除）。
