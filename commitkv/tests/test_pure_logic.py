"""纯逻辑本地自测（numpy + torch CPU，无需 GPU/transformers）。

在 repos/commitkv/ 下运行：
    python tests/test_pure_logic.py
"""

import os
import sys

# 保证 cwd=repos/commitkv 在 sys.path 上，可 import 顶层模块
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from segmentation import segment_event, segment_trajectory, resident_pages_at
from eval import (score_gpqa, score_math, score_frames,
                  extract_choice_letter, extract_boxed)
from tools import parse_action, parse_final_answer, build_system_prompt, Tool
from kv_compress import commitkv_retire, snapkv_keep
from commitkv import deletion_effect, classify_lifecycle, joint_validation
from model import _measure_deletion_effect_torch


def test_segmentation():
    assert segment_event(0, 35, 16) == [(0, 16), (16, 32), (32, 35)]
    events = [
        {"type": "context", "start": 0, "end": 10},
        {"type": "turn", "start": 10, "end": 30},
        {"type": "observation", "start": 30, "end": 33},
    ]
    pages = segment_trajectory(events, 16)
    assert pages[0] == {"start": 0, "end": 10, "event": 0, "type": "context"}
    assert pages[-1] == {"start": 30, "end": 33, "event": 2, "type": "observation"}
    # 区间 [0,10) [10,30) [30,33) 按 page=16 切：10 + 16 + 4 + 3 = 4 页
    assert [(p["start"], p["end"]) for p in pages] == [(0, 10), (10, 26), (26, 30), (30, 33)]
    res = resident_pages_at(pages, 30)
    assert [pages[i]["start"] for i in res] == [0, 10, 26]
    print("[PASS] segmentation")


def test_eval():
    # GPQA 字母提取
    assert score_gpqa("Final Answer: B", "B") == 1.0
    assert score_gpqa("... \\boxed{D}", "D") == 1.0
    assert score_gpqa("Final Answer: A", "B") == 0.0
    assert extract_choice_letter("答案：C") == "C"
    # MATH boxed
    assert score_math("Final Answer: \\boxed{42}", "42") == 1.0
    assert score_math("... \\boxed{\\frac{3}{5}}", "\\frac{3}{5}") == 1.0
    assert score_math("Final Answer: \\boxed{41}", "42") == 0.0
    assert score_math("Final Answer: 42", "42") == 1.0      # 无 boxed 退化为整段匹配
    assert extract_boxed("...\\boxed{7}") == "7"
    # FRAMES 字符串包含
    assert score_frames("Final Answer: 87 years", "87") == 1.0
    assert score_frames("Final Answer: 88", "87") == 0.0
    print("[PASS] eval")


def test_tools():
    txt = "Thought: need info\nAction: request_document[\"Punxsutawney Phil\"]"
    assert parse_action(txt) == ("request_document", "\"Punxsutawney Phil\"")
    assert parse_final_answer(txt) is None
    txt2 = "Final Answer: 87"
    assert parse_final_answer(txt2) == "87"
    assert parse_action(txt2) is None
    t = Tool("request_document", lambda x: f"doc:{x}", "fetch a doc")
    sys_prompt = build_system_prompt([t])
    assert "request_document" in sys_prompt and "Action:" in sys_prompt
    print("[PASS] tools")


def test_commitkv_retire():
    from config import Config
    cfg = Config()
    # 8 页：前2 completion(high->low)，中4 dormant(low->low)，后2 still_active(high->high)
    d_pre = np.concatenate([np.full(2, 0.5), np.full(4, 0.001), np.full(2, 0.5)])
    d_post = np.concatenate([np.full(2, 0.001), np.full(4, 0.001), np.full(2, 0.5)])
    # 用更大的集合保证 percentile 干净
    d_pre = np.concatenate([np.full(2, 0.5), np.full(14, 0.001), np.full(2, 0.5), np.full(2, 0.001)])
    d_post = np.concatenate([np.full(2, 0.001), np.full(14, 0.001), np.full(2, 0.5), np.full(2, 0.5)])
    pages = [{"start": i, "end": i + 1} for i in range(len(d_pre))]
    retire, states = commitkv_retire(pages, d_pre, d_post, cfg)
    # 只有 completion 页被退役（前2个），且 joint validation 可能进一步筛
    assert all(states[i] == "completion" for i in retire), "只应退役 completion 页"
    assert set(states[2:16]) == {"dormant"}, "中间应是 dormant"
    print(f"[PASS] commitkv_retire (retire={retire})")


def test_snapkv_keep():
    N = 100
    importance = np.random.RandomState(0).rand(N)
    keep = snapkv_keep(importance, budget=50, recent_window=16, kernel=5)
    assert keep.sum() == 50
    assert keep[-16:].all(), "最近 16 token 必须全保留"
    print("[PASS] snapkv_keep")


def test_torch_vs_numpy_deletion_effect():
    rng = np.random.RandomState(0)
    H, W, N, D = 4, 8, 20, 16
    V = rng.randn(H, N, D)
    A = rng.rand(H, W, N)
    A = A / A.sum(axis=2, keepdims=True)          # softmax 归一化
    page_cols = np.array([3, 4, 5, 6])

    d_np = max(deletion_effect(A[h], V[h], page_cols) for h in range(H))
    d_torch = _measure_deletion_effect_torch(
        torch.tensor(A, dtype=torch.float64),
        torch.tensor(V, dtype=torch.float64),
        torch.tensor(page_cols, dtype=torch.long),
    )
    assert abs(d_np - d_torch) < 1e-8, f"numpy={d_np} torch={d_torch}"
    print(f"[PASS] torch deletion effect == numpy ({d_np:.6f})")


if __name__ == "__main__":
    test_segmentation()
    test_eval()
    test_tools()
    test_commitkv_retire()
    test_snapkv_keep()
    test_torch_vs_numpy_deletion_effect()
    print("\n全部通过 [PASS]")
