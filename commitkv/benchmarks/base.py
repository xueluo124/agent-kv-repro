"""Benchmark 抽象基类 + 数据加载辅助。

每个 benchmark 提供：
- name
- load(data_dir, max_samples) -> list[dict]   原始样本
- build_prompt(example) -> str                初始 prompt（首轮用户消息）
- build_tools() -> ToolRegistry               工具（推理类返回空注册表）
- evaluate(pred_text, example) -> float       [0,1] 单样本得分
- is_tool_calling -> bool

数据加载：优先读本地 JSONL/JSON（服务器上从 hf-mirror 下好、落盘），
无本地文件时退回 datasets.load_dataset。
"""

import json
import os

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools import ToolRegistry


def _read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, list) else data.get("data", [])


def load_local(local_path):
    """读本地 JSONL/JSON；不存在返回 None。"""
    if not local_path or not os.path.exists(local_path):
        return None
    if local_path.endswith(".jsonl"):
        return _read_jsonl(local_path)
    return _read_json(local_path)


def load_hf(name, config=None, split="test"):
    """退回 datasets.load_dataset（服务器端用）。"""
    try:
        from datasets import load_dataset
    except Exception:
        raise RuntimeError(
            f"未找到本地数据且 datasets 不可用，无法加载 {name}。请先按 runbook 下载数据落盘。"
        )
    if config:
        ds = load_dataset(name, config, split=split)
    else:
        ds = load_dataset(name, split=split)
    return [dict(x) for x in ds]


class Benchmark:
    name = "base"
    is_tool_calling = False

    def load(self, data_dir, max_samples=-1):
        raise NotImplementedError

    def build_prompt(self, example):
        raise NotImplementedError

    def build_tools(self, example=None):
        return ToolRegistry()

    def evaluate(self, pred_text, example):
        raise NotImplementedError

    def _truncate(self, examples, max_samples):
        if max_samples is not None and max_samples > 0:
            return examples[:max_samples]
        return examples
