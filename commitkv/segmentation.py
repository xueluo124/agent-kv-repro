"""轨迹事件 → page 切分。

CommitKV 把 agent 轨迹按 event（reasoning / tool_call / observation）切段，
每个 event 再切成连续 page（每页 ≤ G token）。page 是测量删除效应、后续可能
被淘汰 KV 状态的基本单位。

本模块纯 numpy，不依赖模型，可本地单测。
"""

import numpy as np


def segment_event(start, end, page_size):
    """把单个 event 的 token 区间 [start, end) 切成连续 page。

    Returns
    -------
    list[tuple[int, int]] : 每个 page 的 (start, end)。
    """
    assert end >= start, f"event 区间非法: start={start} end={end}"
    pages = []
    s = start
    while s < end:
        e = min(s + page_size, end)
        pages.append((s, e))
        s = e
    return pages


def segment_trajectory(events, page_size):
    """把整条轨迹（多个 event）切成 pages。

    Parameters
    ----------
    events : list[dict]
        每个 event 含 'start'/'end'（token 下标）与 'type'（reasoning/tool_call/observation）。
    page_size : int
        每页最大 token 数 G。

    Returns
    -------
    list[dict] : 每个 page 含 start/end/event(事件序号)/type。
    """
    pages = []
    for ei, ev in enumerate(events):
        for (s, e) in segment_event(ev["start"], ev["end"], page_size):
            pages.append({
                "start": s,
                "end": e,
                "event": ei,
                "type": ev.get("type", "unknown"),
            })
    return pages


def pages_to_index_sets(pages):
    """把 pages 转成每个 page 的 token 下标数组（供 deletion_effect 用）。"""
    return [np.arange(p["start"], p["end"], dtype=int) for p in pages]


def resident_pages_at(pages, pos):
    """返回在位置 pos 之前已 fully resident（end <= pos）的 page 下标。

    删除效应只能在「page 的 token 全部已进入 KV cache」时测量。
    """
    return [i for i, p in enumerate(pages) if p["end"] <= pos]
