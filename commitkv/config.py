"""实验配置：模型路径、CommitKV 超参、agent 与 benchmark 设置。

CommitKV 超参默认值取自论文 arXiv:2608.07855 §4.1（"We set"）：
    W = 8, G = 16, eta = 0.125, tau_use = 0.05, tau_dead = tau_joint = 0.01,
    rho_use = 0.75, rho_dead = 0.25。
预算（kv_budget）三档：2048 / 4096 / 8192（论文 Table 1/2）。
"""

from dataclasses import dataclass, field


@dataclass
class Config:
    # ---- 模型 ----
    model_path: str = "/workspace/Qwen3-8B"           # 容器内路径
    attn_implementation: str = "eager"                # 必须 eager：SDPA 不产出 attention 权重
    dtype: str = "bfloat16"
    device_map: str = "cuda:0"                        # 单卡（29.4G 能跑，比双卡快 2-3 倍）；双卡切分 inter-GPU 通信太慢
    max_memory: dict = None                           # 单卡不需要
    max_new_tokens: int = 2048                        # 单样本生成上限

    # ---- 采样 ----
    temperature: float = 0.0                          # 复现实验用贪婪解码（0 表示 greedy）
    top_p: float = 1.0

    # ---- CommitKV 超参（论文 §4.1）----
    page_size: int = 16                               # G
    query_window: int = 8                             # W
    eta: float = 0.125                                # pending 保护比例
    tau_use: float = 0.05                             # 绝对删除效应 high 阈值
    tau_dead: float = 0.01                            # 绝对删除效应 low 阈值
    tau_joint: float = 0.01                           # joint validation 阈值
    rho_use: float = 0.75                             # percentile high 阈值
    rho_dead: float = 0.25                            # percentile low 阈值
    max_scan_pages: int = 64                          # 每次 commit 最多扫描页数
    max_pending_pages: int = 16                       # 最多保护 pending 页数
    kv_budget: int = 4096                             # B：KV token 预算（2048/4096/8192）
    compress_every: int = 128                         # 每解码 N token 触发一次压缩 checkpoint（论文设置）

    # ---- SnapKV ----
    snapkv_window: int = 32                           # 聚合 prompt-end attention 的 query 窗口
    snapkv_kernel: int = 5                            # max-pooling kernel 大小
    snapkv_recent: int = 64                           # 永远保留的最近 token 数

    # ---- AgentKV ----
    agentkv_q: int = 32                               # 总 representative query 预算（每 phase 容量 q/4）

    # ---- Agent ----
    max_turns: int = 10                               # 最多 ReAct 轮数（FRAMES socrates max_hops=10）

    # ---- benchmark ----
    benchmark: str = "gpqa"
    max_samples: int = -1                             # -1 = 全部；调试用（如 10）

    # ---- 运行 ----
    method: str = "fullkv"                            # fullkv / snapkv / commitkv
    data_dir: str = ""                                # benchmark 数据目录（本地 JSONL）
    out_dir: str = "results"


def budget_choices():
    return (2048, 4096, 8192)
