"""工具注册 + ReAct 输出解析。

采用经典 ReAct 文本协议（Yao et al. 2022），比依赖 Qwen3 原生 tool token 更稳、
且便于在自定义多轮循环里精确切出「tool-call commit 边界」：

    Thought: ...                      # 推理
    Action: request_document["X"]     # 工具调用（commit 边界 = 此行结束）
    Observation: <tool output>        # 由 harness 注入，非模型生成
    ...
    Final Answer: <answer>            # 最终答案

本模块纯逻辑，可本地单测。
"""

import re

ACTION_RE = re.compile(
    r"^\s*(?:action|工具调用)\s*[:：]\s*([A-Za-z_][A-Za-z0-9_]*)\s*\[(.*)\]\s*$",
    flags=re.IGNORECASE | re.MULTILINE,
)
FINAL_RE = re.compile(
    r"^\s*(?:final\s*answer|最终答案)\s*[:：]\s*(.+?)\s*$",
    flags=re.IGNORECASE | re.MULTILINE,
)


class Tool:
    """一个可调用工具。"""
    def __init__(self, name, func, description=""):
        self.name = name
        self.func = func
        self.description = description

    def __call__(self, arg):
        return self.func(arg)

    def schema_line(self):
        return f"{self.name}[<arg>]"


def parse_action(text):
    """解析文本里最后一个 Action 行，返回 (tool_name, arg_str) 或 None。

    取「最后一个」是因为模型可能先废话再调用；我们只关心它最终要调的工具。
    """
    matches = list(ACTION_RE.finditer(text or ""))
    if not matches:
        return None
    m = matches[-1]
    return m.group(1).strip(), m.group(2).strip()


def parse_final_answer(text):
    """解析 Final Answer 后的内容；无则返回 None。"""
    matches = list(FINAL_RE.finditer(text or ""))
    if not matches:
        return None
    return matches[-1].group(1).strip()


def is_final(text):
    """是否已给出最终答案。"""
    return parse_final_answer(text) is not None


def build_system_prompt(tools):
    """构造含工具协议说明的 system prompt。"""
    lines = [
        "You are a helpful assistant solving a task step by step.",
        "You may call a tool with exactly one line:",
        "Action: <tool_name>[<argument>]",
        "",
        "Available tools:",
    ]
    for t in tools:
        lines.append(f"- {t.schema_line()}: {t.description}")
    lines += [
        "",
        "After each Action the system will append an Observation line.",
        "When you have enough information, reply with exactly one line:",
        "Final Answer: <your answer>",
    ]
    return "\n".join(lines)


class ToolRegistry:
    """工具名 → Tool 的注册表，含越界/幻觉工具处理。"""
    def __init__(self):
        self.tools = {}

    def register(self, tool):
        self.tools[tool.name] = tool

    def names(self):
        return list(self.tools.keys())

    def execute(self, name, arg):
        """执行工具；未知工具抛 KeyError（由上层记为 hallucination）。"""
        if name not in self.tools:
            raise KeyError(f"unknown tool: {name}")
        return self.tools[name](arg)
