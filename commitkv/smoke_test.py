"""服务器端 smoke test：验证 QwenAgentModel 的基本 wiring（在跑全量前先跑这个）。

验证三件事：
1. 绝对位置追踪正确（positions == arange(0, N)）。
2. no-op 淘汰（keep 全 True）是恒等操作，logits 不变。
3. 真实淘汰（删最后 k 个 token）后形状正确、logits 有限、可继续生成。

用法（容器内 venv_qwen3）：
    cd /workspace/commitkv
    python smoke_test.py --model_path /workspace/Qwen3-8B
"""

import argparse
import numpy as np
import torch

from config import Config
from model import QwenAgentModel
from agent import conversation_start


def greedy_next(logits):
    return int(torch.argmax(logits, dim=-1).item())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", default="/workspace/Qwen3-8B")
    args = p.parse_args()

    cfg = Config(model_path=args.model_path, attn_implementation="eager")
    model = QwenAgentModel(cfg)
    tok = model.tokenizer

    prompt = conversation_start("You are a helpful assistant.", "What is 2+2?")
    N = 12

    # ---- Session A：解码后做 no-op 淘汰 ----
    sA = model.new_session()
    logits = model.prefill(prompt, sA)
    for _ in range(N):
        logits = model.decode_step(greedy_next(logits), sA)
    posA = model.positions_np(sA).copy()
    assert (posA == np.arange(len(posA))).all(), f"位置追踪错误: {posA[:20]}..."
    print(f"[1] positions OK, resident={sA.num_resident}, next_pos={sA.next_pos}")

    keep_all = np.ones(sA.num_resident, dtype=bool)
    model.evict(sA, keep_all)
    t_next = greedy_next(logits)
    logitsA = model.decode_step(t_next, sA)

    # ---- Session B：不淘汰 ----
    sB = model.new_session()
    logits = model.prefill(prompt, sB)
    for _ in range(N):
        logits = model.decode_step(greedy_next(logits), sB)
    logitsB = model.decode_step(greedy_next(logits), sB)

    diff = (logitsA - logitsB).abs().max().item()
    print(f"[2] no-op evict logits max-diff = {diff:.2e}")
    assert diff < 1e-3, f"no-op 淘汰改变了 logits（diff={diff}）——检查 evict/位置回传"

    # ---- 真实淘汰：删最后 5 个 token 后继续生成 ----
    keep = np.ones(sA.num_resident, dtype=bool)
    keep[-5:] = False
    model.evict(sA, keep)
    print(f"[3] evict 5 tokens -> resident={sA.num_resident}")
    logits = model.decode_step(greedy_next(logitsA), sA)
    assert torch.isfinite(logits).all(), "淘汰后 logits 出现 NaN"
    tok_text = tok.decode([greedy_next(logits)])
    print(f"[3] continue generation after evict: next token = {tok_text!r}")

    print("\nSMOKE OK —— 可开始全量复现")


if __name__ == "__main__":
    main()
