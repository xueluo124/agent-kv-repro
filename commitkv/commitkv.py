"""CommitKV 核心算法（独立实现，脱离 serving 框架）。

复现 CommitKV (arXiv 2608.07855) 的 lifecycle-aware KV 淘汰逻辑核心数学。
把轨迹按 tool-call/observation 切成 event，每个 event 切成 page（≤G token），
在 pre-commit / post-commit 双窗口测量 page 的删除效应，据此把 page 分成
completion（可退役）与 dormant（保留）等生命周期状态。

本模块只含纯算法，用 numpy 表达，便于在合成数据上先验证公式正确；
后续阶段 B 再接到真实 transformer 的 attention 权重上。
"""

import numpy as np


def deletion_effect(attn_weights, value_states, page_indices):
    """单个 attention head 下 page 的删除效应 D(page)。

    删除效应 = 删掉该 page 的所有 token、对剩余 attention 权重 renormalize 后，
    输出向量的相对变化，在窗口内所有 query 上取最大。

    Parameters
    ----------
    attn_weights : (W, N) float  —— 窗口内 W 个 query 对 N 个 resident key 的
                    softmax 后 attention 权重。
    value_states : (N, D) float  —— N 个 key 的 value 向量。
    page_indices : (k,) int      —— 该 page 占用的 token 下标（[0, N) 的子集）。

    Returns
    -------
    float : D(page) = max_q ||O_q - O'_q|| / ||O_q||（L2 范数）。
    """
    attn_weights = np.asarray(attn_weights, dtype=np.float64)
    value_states = np.asarray(value_states, dtype=np.float64)
    page_indices = np.asarray(page_indices, dtype=int)

    N = attn_weights.shape[1]
    page_mask = np.zeros(N, dtype=bool)
    page_mask[page_indices] = True

    # 原始输出 O = A @ V
    O = attn_weights @ value_states                      # (W, D)
    # 删除 page 后 renormalize
    A_del = attn_weights.copy()
    A_del[:, page_mask] = 0.0
    Z = A_del.sum(axis=1, keepdims=True)
    A_del = A_del / np.maximum(Z, 1e-9)
    O_del = A_del @ value_states                          # (W, D)

    diff = np.linalg.norm(O - O_del, axis=1)              # (W,)
    denom = np.linalg.norm(O, axis=1) + 1e-9
    rel = diff / denom
    return float(rel.max())


def percentile_rank(values):
    """每个值在序列中「严格小于它的占比」，作为 percentile 校准信号。"""
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    ranks = np.array([(values < v).sum() for v in values], dtype=np.float64)
    return ranks / max(n - 1, 1)


def classify_lifecycle(d_pre, d_post,
                       abs_high=0.05, abs_low=0.01,
                       pct_high=0.75, pct_low=0.25):
    """双信号联合判定，把 page 分成生命周期状态。

    「high/low」需要绝对删除效应与相对 percentile 同时满足，否则 uncertain
    （两者缺一不可：所有效应都很小时高 percentile 无意义；都重要时低 percentile
    也可能效应很大）。

    Returns
    -------
    list[str] : 每个 page 的状态，取值 completion / dormant / newly_active /
                still_active / uncertain。
    """
    d_pre = np.asarray(d_pre, dtype=np.float64)
    d_post = np.asarray(d_post, dtype=np.float64)
    P = len(d_pre)

    pct_pre = percentile_rank(d_pre)
    pct_post = percentile_rank(d_post)

    def level(d, pct):
        high = (d >= abs_high) & (pct >= pct_high)
        low = (d <= abs_low) & (pct <= pct_low)
        return high, low

    states = []
    for i in range(P):
        hi_pre, lo_pre = level(d_pre[i], pct_pre[i])
        hi_post, lo_post = level(d_post[i], pct_post[i])
        if hi_pre and lo_post:
            states.append('completion')       # 拿到结果后不再重要 → 可退役
        elif lo_pre and lo_post:
            states.append('dormant')          # 暂时休眠，未来可能 revival → 保留
        elif lo_pre and hi_post:
            states.append('newly_active')
        elif hi_pre and hi_post:
            states.append('still_active')
        else:
            states.append('uncertain')
    return states


def joint_validation(d_post, d_pre, tau_joint=0.01):
    """对 completion candidates 做贪心联合校验。

    按 D_post 递增（D_pre 递减为第二键）排序，只有当「该 page 与已接受集合的
    联合 post-commit 效应」≤ tau_joint 时才接纳。

    注：精确的联合效应需把多个 page 一起删、重算输出变化；这里用「已接受集合 +
    候选的个体 D_post 之和」作为联合效应的保守近似（阶段 B 接真实注意力后再换成
    精确计算）。
    """
    n = len(d_post)
    order = sorted(range(n), key=lambda i: (d_post[i], -d_pre[i]))
    accepted = []
    for i in order:
        joint = d_post[i] + sum(d_post[j] for j in accepted)
        if joint <= tau_joint:
            accepted.append(i)
    return accepted
