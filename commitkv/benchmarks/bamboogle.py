"""Bamboogle：多跳常识问答（推理密集，无工具）。

数据源不确定（非标准 HF 数据集），故做成「读本地 JSONL」的通用 loader：
每行 {"question": ..., "answer": ...}。
评分：答案精确匹配（数学/数值归一化）。
"""

import os

from benchmarks.base import Benchmark, load_local


class Bamboogle(Benchmark):
    name = "bamboogle"
    is_tool_calling = False

    def load(self, data_dir="", max_samples=-1):
        local = os.path.join(data_dir, "bamboogle.jsonl") if data_dir else None
        rows = load_local(local)
        if rows is None:
            raise FileNotFoundError(
                f"Bamboogle 数据未找到（{local}）。请按 runbook 准备本地 JSONL，"
                "每行 {'question':..., 'answer':...}。"
            )
        examples = [
            {"question": r.get("question"), "answer": r.get("answer")}
            for r in rows if r.get("question") and r.get("answer")
        ]
        return self._truncate(examples, max_samples)

    def build_prompt(self, example):
        return (
            f"Question: {example['question']}\n\n"
            "Answer the question. End with exactly one line: Final Answer: <your answer>"
        )

    def evaluate(self, pred_text, example):
        from eval import score_math
        return score_math(pred_text, example["answer"])
