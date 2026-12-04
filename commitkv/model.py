"""Qwen3-8B 模型层：自研多轮生成循环 + attention 捕获 + KV eviction。

为什么自研循环（不用 model.generate）：CommitKV 需要在 tool-call commit 边界
（pre/post-commit 双窗口）测量每个 page 的删除效应，并跨轮复用 + 中途淘汰 KV。
model.generate 封装太死，无法在生成中途拿到 attention 权重、也无法在两次调用间
精确控制绝对位置（RoPE）与淘汰。所以这里手写 decode 循环。

关键设计：
- 绝对位置追踪：session.positions 记录每个 resident token 的绝对位置。淘汰时把
  同一 keep mask 同时作用到 K / V / 位置，RoPE 位置不漂移（论文 §3.6 明确要求
  「同一套 token 索引同时应用到 key、value 与绝对位置」）。
- attention 捕获：decode 阶段 q_len=1，output_attentions 只产 [B,H,1,N]，很省内存；
  只在 commit 边界窗口（W 步）开捕获，prefill 不捕获（避免 L^2 显存爆炸）。
- 删除效应：复用 commitkv.deletion_effect 的公式（O=A@V → 删 page 列并 renormalize
  → 相对变化 max），用 torch 向量化实现，与 numpy 版逐字等价（本地单测验证）。

本文件依赖 GPU + transformers，无法在本地跑；先在服务器 smoke test 验证
「no-op 淘汰后 logits 不变」再全量跑（见 runbook）。
"""

import torch
import numpy as np


# --------------------------------------------------------------------------
# KV cache 会话
# --------------------------------------------------------------------------

class KVCacheSession:
    """一次多轮对话的 KV 状态。"""

    def __init__(self):
        self.past = None          # past_key_values（原样保存，淘汰时归一化）
        self.positions = None     # (N,) LongTensor，每个 resident token 的绝对位置
        self.next_pos = 0         # 下一个要分配的绝对位置
        self.device = None

    @property
    def num_resident(self):
        return 0 if self.positions is None else len(self.positions)


def _extract_kv(past):
    """把 past_key_values 归一化成 list[(k, v)]。

    兼容 transformers 5.x（DynamicCache.layers → DynamicLayer.keys/values）、
    4.x（key_cache/value_cache）与 legacy tuple。
    """
    if past is None:
        return None
    if hasattr(past, "layers"):                       # 5.x
        return [(ly.keys, ly.values) for ly in past.layers]
    if hasattr(past, "key_cache") and hasattr(past, "value_cache"):  # 4.x
        return list(zip(past.key_cache, past.value_cache))
    return [tuple(x) for x in past]                   # legacy tuple


def _measure_deletion_effect_torch(A, V, page_cols):
    """单层删除效应：与 commitkv.deletion_effect 公式一致（torch 向量化）。

    A : (H, W, N)  softmax 后 attention 权重（H 个 q-head）。
    V : (H, N, D)  对应每个 q-head 的 value 状态（GQA 已按 kv-head 映射扩展）。
    page_cols : (k,) 该 page 的列下标。

    返回 D = max over (head, query) 的相对输出变化。
    """
    H, W, N = A.shape
    mask = torch.zeros(N, dtype=torch.bool, device=A.device)
    mask[page_cols] = True

    O = torch.einsum("hwn,hnd->hwd", A, V)                 # (H, W, D)
    A_del = A.clone()
    A_del[:, :, mask] = 0.0
    A_del = A_del / A_del.sum(dim=2, keepdim=True).clamp_min(1e-9)
    O_del = torch.einsum("hwn,hnd->hwd", A_del, V)         # (H, W, D)

    rel = (O - O_del).norm(dim=2) / (O.norm(dim=2) + 1e-9)  # (H, W)
    return rel.max().item()


class AttentionCapture:
    """在 decode 阶段按窗口捕获 attention 权重。

    mode='tail'：滚动保留最后 max_steps 步（pre-commit 窗口）。
    mode='head'：只保留前 max_steps 步（post-commit 窗口）。
    mode='both'：同时保留 head（前 W）与 tail（后 W）——一轮生成里，
                  head 是上一轮 commit 的 post-commit 窗口，tail 是本轮 commit 的
                  pre-commit 窗口。
    """

    def __init__(self, mode="tail", max_steps=8):
        self.mode = mode
        self.max_steps = max_steps
        self.head_steps = []       # 前 max_steps 步
        self.tail_steps = []       # 滚动最后 max_steps 步

    def active(self):
        if self.mode == "head":
            return len(self.head_steps) < self.max_steps
        return True

    def add(self, attentions, phase=None):
        # phase 参数为 PhaseCapture（AgentKV）统一接口保留，AttentionCapture 忽略。
        if self.mode in ("head", "both") and len(self.head_steps) < self.max_steps:
            self.head_steps.append(attentions)
        if self.mode in ("tail", "both"):
            self.tail_steps.append(attentions)
            if len(self.tail_steps) > self.max_steps:
                self.tail_steps = self.tail_steps[-self.max_steps:]

    def _stack(self, steps, num_layers):
        """steps: 每步存 out.attentions（tuple per layer，[B,H,1,N]）→ [num_layers] 个 (H,W,N)。

        窗口内不同 step 的序列长度 N 不同（每步 KV 多 1 token），直接 stack 会 shape
        不匹配。把较短的 attention 右侧零填充到窗口内最大 N——因果注意力下较早 query
        看不到未来 token，权重本来就该是 0，零填充语义正确。
        """
        result = []
        for l in range(num_layers):
            steps_l = [steps[s][l][0, :, 0, :] for s in range(len(steps))]  # (H, N_s)
            n_max = max(x.shape[1] for x in steps_l)
            padded = [torch.nn.functional.pad(x, (0, n_max - x.shape[1]))
                      if x.shape[1] < n_max else x for x in steps_l]
            result.append(torch.stack(padded, dim=1))      # (H, W, n_max)
        return result

    def head_stacked(self, num_layers):
        return self._stack(self.head_steps, num_layers)

    def tail_stacked(self, num_layers):
        return self._stack(self.tail_steps, num_layers)

    def stacked(self, num_layers):
        """兼容旧用法：head 模式给 head，否则给 tail。"""
        return (self.head_stacked(num_layers) if self.mode == "head"
                else self.tail_stacked(num_layers))

    def __len__(self):
        return len(self.tail_steps)


# --------------------------------------------------------------------------
# 模型封装
# --------------------------------------------------------------------------

class QwenAgentModel:
    def __init__(self, cfg):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch_dtype = getattr(torch, cfg.dtype) if hasattr(torch, cfg.dtype) else torch.bfloat16
        self.cfg = cfg
        # 禁用 transformers 5.19 的 caching_allocator_warmup：它在加载时于单卡预分配
        # ~模型大小一半的缓冲，共享服务器上 GPU 一旦被他人占用即 OOM，且无加速收益。
        try:
            import transformers.modeling_utils as _mu
            if hasattr(_mu, "caching_allocator_warmup"):
                _mu.caching_allocator_warmup = lambda *a, **k: None
        except Exception:
            pass
        self.model = AutoModelForCausalLM.from_pretrained(
            cfg.model_path,
            dtype=torch_dtype,
            attn_implementation=cfg.attn_implementation,   # eager
            device_map=cfg.device_map,
            max_memory=cfg.max_memory,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_path)
        self.device = self.model.device          # 输入/position_ids 所在设备（auto 时为 cuda:0）
        self.num_layers = self.model.config.num_hidden_layers
        self.num_heads = self.model.config.num_attention_heads
        self.num_kv_heads = getattr(self.model.config, "num_key_value_heads", self.num_heads)
        self.kv_ratio = self.num_heads // self.num_kv_heads
        self.eos_id = self.tokenizer.eos_token_id

    # ---- 会话 ----

    def new_session(self):
        s = KVCacheSession()
        s.device = self.device
        return s

    # ---- 前向 ----

    def _forward(self, input_ids, position_ids, session, capture):
        # 必须包 no_grad：否则手写循环（不走 model.generate）每步在 autograd 下保留
        # repeat_kv 的中间张量 [1,40,seq,128]（~80 个/步），~50MB/步泄漏，几十步即 OOM。
        # model.generate 内部有 @torch.no_grad() 所以不漏；这里手动补上。
        with torch.no_grad():
            return self.model(
                input_ids=input_ids,
                past_key_values=session.past,
                position_ids=position_ids,
                use_cache=True,
                output_attentions=capture,
                return_dict=True,
            )

    def prefill(self, text, session, capture=None, phase=None):
        """把 text 作为新 token 段 prefill 进 session，返回末 token logits。

        若 capture 非 None，捕获末 token 的 attention 行（[B,H,1,L]）归入 phase
        buffer（AgentKV 的 others/tool phase 用）。注意：prefill 开 output_attentions
        会算整段 [B,H,L,L]，长 observation 时瞬态显存偏高（~L²/层），但捕获后即释放。
        """
        ids = self.tokenizer(text, return_tensors="pt").input_ids.to(self.device)
        L = ids.shape[1]
        pos = torch.arange(session.next_pos, session.next_pos + L,
                           device=self.device).unsqueeze(0)   # (1, L)
        need_capture = capture is not None
        out = self._forward(ids, pos, session, capture=need_capture)
        session.past = out.past_key_values
        new_pos = np.arange(session.next_pos, session.next_pos + L)
        session.positions = (np.concatenate([session.positions, new_pos])
                             if session.positions is not None else new_pos)
        session.next_pos += L
        if need_capture and out.attentions is not None:
            last = tuple(a[:, :, -1:, :] for a in out.attentions)   # 只留末 token 行
            capture.add(last, phase)
        return out.logits[:, -1, :]                            # (1, V)

    def decode_step(self, token_id, session, capture=None, phase=None):
        """喂入单个 token，返回其后的 logits；若 capture 非 None 则捕获 attention。

        phase 非 None 时把该步 attention 归入对应 phase buffer（AgentKV 用）。
        """
        ids = torch.tensor([[token_id]], device=self.device)
        pos = torch.tensor([[session.next_pos]], device=self.device)
        active = capture is not None and capture.active()
        out = self._forward(ids, pos, session, capture=active)
        session.past = out.past_key_values
        session.positions = np.concatenate([session.positions, [session.next_pos]])
        session.next_pos += 1
        if active:
            capture.add(out.attentions, phase)
        return out.logits[:, -1, :]                            # (1, V)

    # ---- 生成 ----

    def generate_turn(self, session, logits, max_new, stop_fn, capture=None, phase_fn=None):
        """从给定 logits 起贪心解码，直到 stop_fn(text) 或 EOS 或超长。

        返回 (token_ids, text)。capture 非 None 时按 capture.mode 捕获窗口；
        phase_fn(text) 非 None 时计算当前 phase 并传给 capture（AgentKV 用）。
        解码用 skip_special_tokens=True，去掉 <|im_end|> 等标记，便于 ReAct 解析。
        """
        ids = []
        for _ in range(max_new):
            next_tok = int(torch.argmax(logits, dim=-1).item())
            ids.append(next_tok)
            if next_tok == self.eos_id:
                break
            text = self.tokenizer.decode(ids, skip_special_tokens=True)
            phase = phase_fn(text) if phase_fn is not None else None
            logits = self.decode_step(next_tok, session, capture, phase=phase)
            if stop_fn(text):
                break
        return ids, self.tokenizer.decode(ids, skip_special_tokens=True)

    # ---- KV 观测 / 淘汰 ----

    def value_cache(self, session):
        """返回 [num_layers] 个 value cache (B, H_kv, N, D)。"""
        kv = _extract_kv(session.past)
        return [kv[l][1] for l in range(self.num_layers)]

    def positions_np(self, session):
        return session.positions

    def evict(self, session, keep_mask):
        """按 keep_mask（(N,) bool，相对 resident 顺序）淘汰 KV 与位置。

        原地改每个 layer 的 keys/values（5.x 已验证 no-op evict 后 logits 不变）。
        keep mask 逐层放到对应 device（多卡 shard 时各层 device 不同）。
        """
        keep_np = np.asarray(keep_mask, dtype=bool)
        past = session.past
        if hasattr(past, "layers"):                       # 5.x：原地改
            for ly in past.layers:
                keep = torch.as_tensor(keep_np, dtype=torch.bool, device=ly.keys.device)
                ly.keys = ly.keys[:, :, keep, :].contiguous()
                ly.values = ly.values[:, :, keep, :].contiguous()
        elif hasattr(past, "key_cache"):                  # 4.x
            for l in range(self.num_layers):
                keep = torch.as_tensor(keep_np, dtype=torch.bool, device=past.key_cache[l].device)
                past.key_cache[l] = past.key_cache[l][:, :, keep, :].contiguous()
                past.value_cache[l] = past.value_cache[l][:, :, keep, :].contiguous()
        else:                                             # legacy tuple
            kv = _extract_kv(past)
            session.past = tuple(
                (k[:, :, torch.as_tensor(keep_np, dtype=torch.bool, device=k.device), :].contiguous(),
                 v[:, :, torch.as_tensor(keep_np, dtype=torch.bool, device=v.device), :].contiguous())
                for (k, v) in kv
            )
        session.positions = session.positions[keep_np]

    # ---- 删除效应（CommitKV 核心测量）----

    def measure_page_effect(self, stacked, value_cache_list, positions_np_arr,
                            page_abs_start, page_abs_end):
        """测量一个 page（绝对位置区间）的删除效应。

        stacked : [num_layers] 个 (H, W, N) attention（来自 AttentionCapture.stacked）。
        value_cache_list : [num_layers] 个 (B, H_kv, N, D)。
        positions_np_arr : (N,) 当前 resident 绝对位置。
        返回 D = max over (layer, q_head) 的删除效应。
        """
        # 以 attention 的 token 数为准对齐：head 窗口场景下 A 的 N（窗口最大长度）
        # 小于当前 KV 全长，einsum 要求 A 与 V 的 N 一致，故截断 positions/value。
        n_align = stacked[0].shape[2]
        pos = positions_np_arr[:n_align]
        cols = np.where((pos >= page_abs_start) & (pos < page_abs_end))[0]
        if len(cols) == 0:
            return 0.0
        best = 0.0
        for l in range(self.num_layers):
            A = stacked[l]                                     # (H, W, N_a)  —— 该层 device
            v = value_cache_list[l][0][:, :n_align, :]         # (H_kv, N_a, D)
            if self.num_kv_heads < self.num_heads:
                v = v.repeat_interleave(self.kv_ratio, dim=0)  # (H, N_a, D)
            cols_t = torch.as_tensor(cols, device=A.device)    # 逐层 device（多卡）
            d = _measure_deletion_effect_torch(A, v, cols_t)
            best = max(best, d)
        return best
