"""ReAct agent 循环：多轮生成 + 工具调用 + commit 边界追踪 + KV 压缩。

三种压缩方法：
- fullkv：不淘汰。
- snapkv：每轮结束用 prompt-end attention（本轮的 tail 窗口）聚合每个 key token 的
  重要性，保留 top-(budget-最近) + 最近 token。
- commitkv：在 tool-call commit 边界测 page 删除效应，双窗口（pre/post-commit）分类
  生命周期，只退役 completion 页（dormant 保留）。

CommitKV 时序（v1 简化：eviction 延迟一轮、在 turn 边界做 checkpoint）：
  1. 每轮生成时用 "both" 捕获：head=本轮前 W 步（作为上一轮 commit 的 post-commit 窗口），
     tail=本轮后 W 步（作为本轮 commit 的 pre-commit 窗口）。
  2. 上一轮 commit 的 d_post 用本轮 head 窗口 + 当前 KV 测量 → 分类 → joint validation
     → 退役 → evict。
  3. 本轮若以 tool-call 结束，立即用本轮 tail 窗口 + 当前（evict 后）KV 测 d_pre 存起来。
  说明：d_pre 在 commit 时刻测、d_post 在下一轮测，两侧都用「当时」的 KV，无错位。
"""

import numpy as np

from tools import parse_action, parse_final_answer, build_system_prompt
from model import AttentionCapture
from segmentation import segment_trajectory
from kv_compress import commitkv_retire, snapkv_keep
from agentkv import PhaseCapture, detect_decode_phase, agentkv_importance, agentkv_keep


IM_START = "<|im_start|>"
IM_END = "<|im_end|>"


def conversation_start(system, user):
    return (f"{IM_START}system\n{system}{IM_END}\n"
            f"{IM_START}user\n{user}{IM_END}\n"
            f"{IM_START}assistant\n")


def observation_text(result):
    return f"\nObservation: {result}\n"


def _has_complete_boxed(text):
    """判断 text 中最后一个 \\boxed{...} 是否已闭合（balanced braces）。

    marker 已含开括号 {，故 depth 从 1 起；支持嵌套（如 \\boxed{\\frac{3}{5}}）。
    """
    marker = "\\boxed{"
    if marker not in text:
        return False
    last = text.rfind(marker)
    depth = 1                                   # marker 的 { 已打开一层
    for ch in text[last + len(marker):]:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return True
    return False


def _stop_fn(text):
    if parse_action(text) is not None:
        return True
    fa = parse_final_answer(text)
    if fa is None:
        return False
    stripped = fa.rstrip()
    if "\\boxed{" in text:
        # 含 \boxed 必须等它闭合才算完整
        return _has_complete_boxed(text)
    # 无 \boxed：内容以 $ 或 \ 结尾 → 残缺 LaTeX，继续等
    if stripped.endswith("$") or stripped.endswith("\\"):
        return False
    return True


def _clean_arg(arg):
    arg = arg.strip()
    if len(arg) >= 2 and arg[0] in "\"'" and arg[-1] in "\"'":
        arg = arg[1:-1]
    return arg.strip()


def _aggregate_importance(stacked, num_layers):
    """把 [layers][H,W,N] attention 聚合成 (N,) token 重要性（SnapKV 用）。"""
    imp = None
    for l in range(num_layers):
        A = stacked[l]                              # (H, W, N) bf16
        s = A.float().sum(dim=0).sum(dim=0)         # (N,) float32（bf16 不能直接 .numpy()）
        imp = s if imp is None else imp + s
    return imp.cpu().numpy()


def _pages_resident_upto(pages, pos, max_pages=None):
    """返回在 pos 前已 fully resident 的 page 下标（取最近 max_pages 个）。"""
    idx = [i for i, p in enumerate(pages) if p["end"] <= pos]
    if max_pages is not None:
        idx = idx[-max_pages:]
    return idx


def _retire_to_keep_mask(positions_np, pages, retire):
    """把退役 page 转成 resident token 的 keep mask。"""
    keep = np.ones(len(positions_np), dtype=bool)
    for i in retire:
        p = pages[i]
        keep[(positions_np >= p["start"]) & (positions_np < p["end"])] = False
    return keep


def run_agent(model, benchmark, example, cfg):
    """跑一个样本，返回结果 dict（含预测答案、KV 统计、方法内计数）。"""
    method = cfg.method
    W = cfg.query_window
    G = cfg.page_size

    session = model.new_session()
    registry = benchmark.build_tools(example)
    tools = list(registry.tools.values())
    system = build_system_prompt(tools)
    user = benchmark.build_prompt(example)

    # 记录事件（绝对位置区间）：context / turn / observation
    events = [{"type": "context", "start": 0, "end": 0}]
    # AgentKV：PhaseCapture 跨轮持久，buffers 累积整个轨迹的 phase 代表 query
    agentkv_cap = PhaseCapture(cfg.agentkv_q) if method == "agentkv" else None
    if method == "agentkv":
        logits = model.prefill(conversation_start(system, user), session, agentkv_cap, "others")
    else:
        logits = model.prefill(conversation_start(system, user), session)
    events[0]["end"] = session.next_pos

    pred_answer = None
    final_text = None
    pending = None                      # 上一轮 commit 的 {pages, resident, d_pre}
    peak_resident = session.num_resident
    evictions = 0

    for turn in range(cfg.max_turns):
        # fullkv 不压缩，无需捕获 attention（避免长生成时 output_attentions 显存暴涨）
        capture = (agentkv_cap if method == "agentkv" else
                   (AttentionCapture("both", W) if method != "fullkv" else None))
        phase_fn = detect_decode_phase if method == "agentkv" else None
        turn_start = session.next_pos
        ids, text = model.generate_turn(session, logits, cfg.max_new_tokens,
                                        _stop_fn, capture, phase_fn)
        turn_end = session.next_pos
        events.append({"type": "turn", "start": turn_start, "end": turn_end})
        peak_resident = max(peak_resident, session.num_resident)

        # ---- 解析 stop 原因（先于任何 evict，保证下面测量都用 full KV）----
        action = parse_action(text)
        final = parse_final_answer(text)

        # ---- CommitKV：本轮 commit 的 d_pre（本轮 tail 窗口，full KV，先测）----
        new_pending = None
        if method == "commitkv" and action is not None and len(capture) > 0:
            pages = segment_trajectory(events, G)
            resident = _pages_resident_upto(pages, turn_end, cfg.max_scan_pages)
            tail = capture.tail_stacked(model.num_layers)
            values = model.value_cache(session)
            positions = model.positions_np(session)
            d_pre = {
                i: model.measure_page_effect(tail, values, positions,
                                             pages[i]["start"], pages[i]["end"])
                for i in resident
            }
            new_pending = {"pages": pages, "resident": resident, "d_pre": d_pre}

        # ---- CommitKV：上一轮 commit 的 d_post（本轮 head 窗口，full KV）→ evict ----
        if method == "commitkv" and pending is not None and len(capture) > 0:
            head = capture.head_stacked(model.num_layers)
            values = model.value_cache(session)
            positions = model.positions_np(session)
            d_post = {
                i: model.measure_page_effect(head, values, positions,
                                             pending["pages"][i]["start"],
                                             pending["pages"][i]["end"])
                for i in pending["resident"]
            }
            d_pre = [pending["d_pre"][i] for i in pending["resident"]]
            retire_local, states = commitkv_retire(
                [pending["pages"][i] for i in pending["resident"]],
                d_pre, [d_post[i] for i in pending["resident"]], cfg,
            )
            retire = [pending["resident"][j] for j in retire_local]
            if retire:
                keep = _retire_to_keep_mask(positions, pending["pages"], retire)
                model.evict(session, keep)
                evictions += len(retire)
        pending = new_pending

        # ---- SnapKV：本轮结束按 tail 窗口压缩到预算 ----
        if method == "snapkv" and len(capture) > 0:
            tail = capture.tail_stacked(model.num_layers)
            importance = _aggregate_importance(tail, model.num_layers)
            if len(importance) > cfg.kv_budget:
                keep = snapkv_keep(importance, cfg.kv_budget,
                                   cfg.snapkv_recent, cfg.snapkv_kernel)
                before = session.num_resident
                model.evict(session, keep)
                evictions += (before - session.num_resident)

        # ---- AgentKV：本轮结束按四 phase 并集打分压缩到预算（代表 query 从 recency 换成 phase 并集）----
        if method == "agentkv":
            stacked = capture.stacked(model.num_layers)
            if stacked is not None:
                importance = agentkv_importance(stacked, model.num_layers)
                if len(importance) == session.num_resident and len(importance) > cfg.kv_budget:
                    keep = agentkv_keep(importance, cfg.kv_budget,
                                        cfg.snapkv_recent, cfg.snapkv_kernel)
                    before = session.num_resident
                    model.evict(session, keep)
                    capture.clear()                    # 淘汰后清空旧 attention，下一轮重新捕获
                    evictions += (before - session.num_resident)

        # ---- 结束条件 ----
        if final is not None:
            pred_answer = final
            final_text = text
            break
        if action is None:
            # 模型没产出 Action 也没 Final Answer（异常），取全文作答案
            pred_answer = text
            final_text = text
            break

        # ---- 执行工具 + 追加 observation ----
        tool_name, arg = action
        arg = _clean_arg(arg)
        try:
            result = registry.execute(tool_name, arg)
        except KeyError:
            result = f"ERROR: unknown tool '{tool_name}'"
        obs_start = session.next_pos
        if method == "agentkv":
            logits = model.prefill(observation_text(result), session, agentkv_cap, "tool")
        else:
            logits = model.prefill(observation_text(result), session)
        events.append({"type": "observation", "start": obs_start,
                       "end": session.next_pos})

    return {
        "pred_answer": pred_answer or "",
        "final_text": final_text or "",
        "peak_resident": peak_resident,
        "final_resident": session.num_resident,
        "num_evictions": evictions,
        "num_turns": turn,
        "hallucinations": example.get("_hallucinations", 0),
        "hops": example.get("_hops", 0),
    }
