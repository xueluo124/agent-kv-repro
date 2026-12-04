"""AgentKV: phase-aware KV eviction 的算法级复现。

核心创新（论文 arXiv:2609.14872）：representative queries 从「最近窗口」换成
「四 phase 并集」，避免 recency bias 低估未来 phase 需要的 key；打分器仍是
SnapKV 式 mean-attention，淘汰仍是 top-B + sink/recent。

本复现用 ReAct 文本协议（非 Qwen3 原生 <think>/<tool_call> marker）映射四 phase：
- others = system + user（prefill）
- think  = assistant 推理（decode，出现 Action 行之前）
- act    = assistant 的 "Action: tool[arg]" 行（decode）
- tool   = harness 注入的 "Observation: ..."（prefill）

主超参对齐论文：q=32 总 representative 预算（每 phase 容量 8）。
"""
import numpy as np
import torch

from tools import parse_action

PHASES = ("think", "act", "tool", "others")


def detect_decode_phase(text):
    """decode 阶段当前 phase：已出现 Action 行 → act，否则 think。"""
    return "act" if parse_action(text) is not None else "think"


class PhaseCapture:
    """按 phase 维护 representative query（attention）的 FIFO buffer。

    每个 phase 存最近 cap=q//4 个 attention 捕获（tuple per layer，[B,H,1,N]）。
    """

    def __init__(self, q=32):
        self.q = q
        self.cap = q // 4
        self.buffers = {p: [] for p in PHASES}

    def add(self, attentions, phase):
        if phase not in self.buffers:
            phase = "others"
        buf = self.buffers[phase]
        buf.append(attentions)
        if len(buf) > self.cap:
            self.buffers[phase] = buf[-self.cap:]

    def active(self):
        """每步都捕获（AgentKV 需要四路 buffer 持续更新）。"""
        return True

    def clear(self):
        """淘汰后清空缓冲区（淘汰后的 KV 位置变了，旧 attention 已失效）。

        tool 观察在下一轮 prefill 会重新捕获，跨轮仍累积；others 只在首轮捕获，
        首轮淘汰后丢失（可接受的近似）。
        """
        for p in PHASES:
            self.buffers[p] = []

    def __len__(self):
        return sum(len(b) for b in self.buffers.values())

    def _union_steps(self):
        return [a for p in PHASES for a in self.buffers[p]]

    def stacked(self, num_layers):
        """四路 buffer 并集 → [num_layers] 个 (H, W, N)（右侧零填充对齐，因果语义正确）。"""
        steps = self._union_steps()
        if not steps:
            return None
        result = []
        for l in range(num_layers):
            steps_l = [s[l][0, :, 0, :] for s in steps]          # (H, N_s)
            n_max = max(x.shape[1] for x in steps_l)
            padded = [torch.nn.functional.pad(x, (0, n_max - x.shape[1]))
                      if x.shape[1] < n_max else x for x in steps_l]
            result.append(torch.stack(padded, dim=1))            # (H, W, n_max)
        return result


def agentkv_importance(stacked, num_layers):
    """把四路并集的 attention 聚合成 (N,) token 重要性（与 SnapKV 相同，仅代表来源不同）。"""
    imp = None
    for l in range(num_layers):
        A = stacked[l]                              # (H, W, N) bf16
        s = A.float().sum(dim=0).sum(dim=0)         # (N,) float32
        imp = s if imp is None else imp + s
    return imp.cpu().numpy()


def agentkv_keep(importance, budget, recent_window, kernel=5):
    """淘汰决策与 SnapKV 相同（top-B + recent）。"""
    from kv_compress import snapkv_keep
    return snapkv_keep(importance, budget, recent_window, kernel)
