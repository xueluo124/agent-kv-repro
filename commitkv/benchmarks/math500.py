"""MATH-500：竞赛数学（500 题，Hendrycks MATH 的精选子集）。

数据：HF `HuggingFaceH4/MATH-500`，split `test`。
字段：problem / answer / solution / subject / level / unique_id。
评分：\\boxed{...} 最终答案精确匹配（含归一化）。
"""

import os

from benchmarks.base import Benchmark, load_local, load_hf


class MATH500(Benchmark):
    name = "math500"
    is_tool_calling = False

    def load(self, data_dir="", max_samples=-1):
        local = os.path.join(data_dir, "math500.jsonl") if data_dir else None
        rows = load_local(local)
        if rows is None:
            rows = load_hf("HuggingFaceH4/MATH-500", split="test")

        examples = []
        for row in rows:
            p = row.get("problem")
            a = row.get("answer")
            if p is None or a is None:
                continue
            examples.append({"problem": p, "answer": a, "subject": row.get("subject")})
        return self._truncate(examples, max_samples)

    def build_prompt(self, example):
        return (
            f"Problem: {example['problem']}\n\n"
            "Solve it step by step and give the final answer inside \\boxed{...}.\n"
            "End with exactly one line: Final Answer: <your answer>"
        )

    def evaluate(self, pred_text, example):
        from eval import score_math
        return score_math(pred_text, example["answer"])
