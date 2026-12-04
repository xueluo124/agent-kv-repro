"""答案提取与 exact-match 评分。

三类 benchmark 的答案格式不同：
- GPQA / 选择题：提取选项字母 A/B/C/D（支持 \\boxed{A}、"(A)"、"答案：A" 等）。
- MATH-500 / AIME25 / Bamboogle：提取最终数值/表达式，支持 \\boxed{...}。
- FRAMES：自由文本答案，做字符串归一化后精确匹配。

本模块纯逻辑，可本地单测。
"""

import re


# --------------------------------------------------------------------------
# 通用归一化
# --------------------------------------------------------------------------

def normalize_text(s):
    """归一化自由文本：小写、去空白、去首尾标点。"""
    if s is None:
        return ""
    s = str(s)
    s = s.strip().lower()
    # 去掉 $ 与 LaTeX 常见包装
    s = s.replace("$", "").replace("\\,", "").replace("\\ ", "")
    # 折叠内部空白
    s = re.sub(r"\s+", " ", s)
    # 去掉首尾标点（逗号句号等，但保留内部）
    s = s.strip(" ,.;:\"'()[]{}")
    return s


def extract_final_answer(text):
    """提取「Final Answer:」后的内容（ReAct 协议的最终答案段）。"""
    if text is None:
        return ""
    # 匹配 "Final Answer:" 到结尾（ReAct 格式），取最后一段
    m = re.findall(r"final\s*answer\s*[:：]\s*(.*)", str(text), flags=re.IGNORECASE | re.DOTALL)
    if m:
        return m[-1].strip()
    # 无 Final Answer 标记时退回整段
    return str(text).strip()


def extract_choice_letter(text):
    """从文本提取单选题答案字母 A/B/C/D。

    优先级：\\boxed{X} > "(X)" > "答案：X" > 单独出现的 X。
    """
    if text is None:
        return None
    s = str(text)
    # \boxed{A}
    m = re.search(r"\\boxed\s*\{\s*([A-Da-d])\s*\}", s)
    if m:
        return m.group(1).upper()
    # (A) 或 [A] 或 A.
    m = re.search(r"[\(\[\{]\s*([A-Da-d])\s*[\)\]\}]", s)
    if m:
        return m.group(1).upper()
    # "答案/answer ... : A"
    m = re.search(r"(?:answer|答案|选项)\s*[:：]?\s*([A-Da-d])\b", s, flags=re.IGNORECASE)
    if m:
        return m.group(1).upper()
    # 最后一行单独一个字母
    for line in reversed(s.splitlines()):
        line = line.strip()
        m = re.match(r"^([A-Da-d])[\s\.。)]*$", line)
        if m:
            return m.group(1).upper()
    return None


def extract_boxed(text):
    """提取 \\boxed{...} 内的最终答案（MATH/AIME/Bamboogle 用）。

    支持嵌套花括号（如 \\boxed{\\frac{3}{5}}）；取最后一个 boxed（最终答案通常在最后）。
    """
    if text is None:
        return None
    s = str(text)
    results = []
    i = 0
    while True:
        m = re.search(r"\\boxed\s*\{", s[i:])
        if not m:
            break
        start = i + m.end()                       # '{' 之后
        depth = 1
        j = start
        while j < len(s) and depth > 0:
            if s[j] == "{":
                depth += 1
            elif s[j] == "}":
                depth -= 1
            j += 1
        results.append(s[start:j - 1].strip())
        i = i + m.start() + len("\\boxed") + 1
    return results[-1] if results else None


def normalize_math_answer(a):
    """归一化数学答案：去 $、逗号分隔符、空白。"""
    if a is None:
        return ""
    a = str(a)
    a = a.replace("$", "").replace(" ", "")
    a = a.replace("\\left", "").replace("\\right", "")
    a = a.replace(",", "")          # 千分位逗号
    a = a.replace("\\text{", "").replace("}", "")
    a = a.lower()
    return a


# --------------------------------------------------------------------------
# 评分入口
# --------------------------------------------------------------------------

def score_gpqa(pred_text, gold_letter):
    """GPQA：预测字母 vs 金标准字母，精确匹配。"""
    pred = extract_choice_letter(extract_final_answer(pred_text))
    if pred is None:
        pred = extract_choice_letter(pred_text)      # 退回全文
    return 1.0 if (pred is not None and pred == str(gold_letter).strip().upper()) else 0.0


def score_math(pred_text, gold_answer):
    """MATH-500 / AIME25 / Bamboogle：boxed 答案精确匹配（含归一化）。"""
    ans = extract_final_answer(pred_text)
    pred = extract_boxed(ans)
    if pred is None:
        pred = ans                                   # 无 boxed 时退回 Final Answer 后的整段
    return 1.0 if normalize_math_answer(pred) == normalize_math_answer(gold_answer) else 0.0


def score_frames(pred_text, gold_answer):
    """FRAMES：金标准答案字符串出现在最终答案里（FRAMES 原版 accuracy 判定）。"""
    ans = normalize_text(extract_final_answer(pred_text))
    gold = normalize_text(gold_answer)
    return 1.0 if (gold and gold in ans) else 0.0
