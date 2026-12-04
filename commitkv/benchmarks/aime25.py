"""AIME25：AIME 2025 数学题（推理密集，无工具，整数答案）。

数据源不固定，做成「读本地 JSONL」的通用 loader：
每行 {"question": ..., "answer": ...}（answer 为整数，存 str 或 int）。
评分：数值归一化后精确匹配。
"""

import os

from benchmarks.base import Benchmark, load_local


class AIME25(Benchmark):
    name = "aime25"
    is_tool_calling = False

    def load(self, data_dir="", max_samples=-1):
        local = os.path.join(data_dir, "aime25.jsonl") if data_dir else None
        rows = load_local(local)
        if rows is None:
            raise FileNotFoundError(
                f"AIME25 数据未找到（{local}）。请按 runbook 准备本地 JSONL，"
                "每行 {'question':..., 'answer':...}。"
            )
        examples = [
            {"question": r.get("question"), "answer": str(r.get("answer")).strip()}
            for r in rows if r.get("question") is not None and r.get("answer") is not None
        ]
        return self._truncate(examples, max_samples)

    def build_prompt(self, example):
        return (
            f"Problem: {example['question']}\n\n"
            "Solve it step by step and give the final integer answer inside \\boxed{...}.\n"
            "End with exactly one line: Final Answer: <your answer>"
        )

    def evaluate(self, pred_text, example):
        from eval import score_math
        return score_math(pred_text, example["answer"])
