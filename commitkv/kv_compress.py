"""KV 压缩策略：CommitKV / SnapKV / FullKV 的「决策层」。

决策层只算「哪些 token/page 要淘汰 / 保留」，真正动 past_key_values 的动作
在 model.py 里做（把同一 token 下标同时作用到 K / V / 绝对位置）。

- CommitKV：复用 commitkv.py 的 classify_lifecycle + joint_validation，输入是
  每个 page 在 pre-commit / post-commit 窗口的删除效应 D_pre / D_post。
- SnapKV：prompt-end attention 聚合每个 key token 的重要性，保留 top-(budget-最近) + 最近。
- FullKV：不淘汰任何东西。

纯 numpy，可本地单测。
"""

import numpy as np

from commitkv import classify_lifecycle, joint_validation


# --------------------------------------------------------------------------
# CommitKV
# --------------------------------------------------------------------------

def commitkv_retire(pages, d_pre, d_post, cfg):
    """CommitKV 生命周期分类 + joint validation，返回退役 page 下标。

    Parameters
    ----------
    pages : list[dict]        当前 resident 的 page 列表（含 start/end）。
    d_pre, d_post : list[float]  每个 page 在 pre/post-commit 窗口的删除效应。

    Returns
    -------
    retire : list[int]        退役 page 在 pages 里的下标。
    states : list[str]        每个 page 的生命周期状态（用于日志/消融）。
    """
    d_pre = np.asarray(d_pre, dtype=np.float64)
    d_post = np.asarray(d_post, dtype=np.float64)
    states = classify_lifecycle(
        d_pre, d_post,
        abs_high=cfg.tau_use, abs_low=cfg.tau_dead,
        pct_high=cfg.rho_use, pct_low=cfg.rho_dead,
    )
    candidates = [i for i, s in enumerate(states) if s == "completion"]
    # joint validation 只在 candidate 集合里做贪心联合校验
    accepted_local = joint_validation(
        [d_post[i] for i in candidates],
        [d_pre[i] for i in candidates],
        cfg.tau_joint,
    )
    retire = [candidates[j] for j in accepted_local]
    return retire, states


# --------------------------------------------------------------------------
# SnapKV
# --------------------------------------------------------------------------

def _max_pool1d(scores, kernel):
    """对重要性分数做 1D max-pooling，避免保留相邻冗余 token。"""
    n = len(scores)
    if kernel <= 1 or n == 0:
        return np.asarray(scores, dtype=np.float64).copy()
    pooled = np.zeros_like(scores, dtype=np.float64)
    half = kernel // 2
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        pooled[i] = scores[lo:hi].max()
    return pooled


def snapkv_keep(importance, budget, recent_window, kernel=5):
    """SnapKV：按 token 重要性保留 budget 个 token。

    Parameters
    ----------
    importance : (N,) float  每个 key token 的重要性（越大越该保留）。
    budget : int             总 KV 预算。
    recent_window : int      无条件保留的最近 token 数。
    kernel : int             max-pooling 核大小。

    Returns
    -------
    keep : (N,) bool         保留 mask。
    """
    N = len(importance)
    importance = np.asarray(importance, dtype=np.float64)
    keep = np.zeros(N, dtype=bool)

    recent_start = max(0, N - recent_window)
    keep[recent_start:] = True

    num_keep_head = max(0, budget - recent_window)
    if num_keep_head <= 0 or recent_start <= 0:
        return keep

    pooled = _max_pool1d(importance[:recent_start], kernel)
    # 只从历史部分挑 top 重要性
    order = np.argsort(-pooled)[:num_keep_head]
    keep[order] = True
    return keep


# --------------------------------------------------------------------------
# FullKV
# --------------------------------------------------------------------------

def fullkv_keep(N):
    """FullKV：全部保留。"""
    return np.ones(N, dtype=bool)


# --------------------------------------------------------------------------
# 统一入口
# --------------------------------------------------------------------------

def select(method, **kwargs):
    """按 method 选择保留 mask（token 级）。

    method: 'fullkv' | 'snapkv' | 'commitkv'
    """
    if method == "fullkv":
        return fullkv_keep(kwargs["N"])
    if method == "snapkv":
        return snapkv_keep(
            kwargs["importance"], kwargs["budget"],
            kwargs.get("recent_window", 64), kwargs.get("kernel", 5),
        )
    if method == "commitkv":
        retire, states = commitkv_retire(
            kwargs["pages"], kwargs["d_pre"], kwargs["d_post"], kwargs["cfg"],
        )
        keep = np.ones(kwargs["N"], dtype=bool)
        # 把退役 page 的 token 下标标为 False
        for i in retire:
            p = kwargs["pages"][i]
            keep[p["start"]:p["end"]] = False
        return keep, states
    raise ValueError(f"unknown method: {method}")
