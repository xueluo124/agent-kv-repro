"""GPQA-Diamond：研究生级别多选题（198 题，Biology/Physics/Chemistry）。

数据：HF `Idavidrein/gpqa`，config `gpqa_diamond`（diamond 子集在 train split）。
字段：Question / Correct Answer / Incorrect Answer 1..3 / Domain / Subdomain。
评分：预测选项字母 == 金标准字母（exact match）。

本模块纯逻辑（除数据加载），可本地自测。
"""

import os
import random

from benchmarks.base import Benchmark, load_local, load_hf


def _get(row, *keys):
    for k in keys:
        if k in row and row[k] is not None:
            return row[k]
    return None


class GPQA(Benchmark):
    name = "gpqa"
    is_tool_calling = False

    def load(self, data_dir="", max_samples=-1):
        local = os.path.join(data_dir, "gpqa_diamond.jsonl") if data_dir else None
        rows = load_local(local)
        if rows is None:
            rows = load_hf("Idavidrein/gpqa", "gpqa_diamond", split="train")

        examples = []
        for row in rows:
            q = _get(row, "Question", "question")
            correct = _get(row, "Correct Answer", "correct_answer", "correct")
            wrong = [
                _get(row, "Incorrect Answer 1", "incorrect_answer_1"),
                _get(row, "Incorrect Answer 2", "incorrect_answer_2"),
                _get(row, "Incorrect Answer 3", "incorrect_answer_3"),
            ]
            if q is None or correct is None or any(w is None for w in wrong):
                continue
            examples.append({"question": q, "correct": correct, "wrong": wrong})
        return self._truncate(examples, max_samples)

    def build_prompt(self, example):
        # 固定 seed 打乱选项，保证复现；gold 字母记为 correct 在打乱后的位置
        rng = random.Random(42 + hash(example["question"]) % 100000)
        options = [example["correct"]] + example["wrong"]
        rng.shuffle(options)
        gold_idx = options.index(example["correct"])
        letters = "ABCD"
        lines = [f"Question: {example['question']}", "", "Options:"]
        for i, opt in enumerate(options):
            lines.append(f"{letters[i]}. {opt}")
        lines.append("")
        lines.append("Answer with the single letter. End with exactly one line: Final Answer: X")
        prompt = "\n".join(lines)
        # 把 gold 字母藏进 example（评测用）
        example["_gold_letter"] = letters[gold_idx]
        example["_options"] = options
        return prompt

    def evaluate(self, pred_text, example):
        from eval import score_gpqa
        gold = example.get("_gold_letter")
        if gold is None:
            gold = example["correct"]
        return score_gpqa(pred_text, gold)
