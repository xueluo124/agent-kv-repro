"""FRAMES：多跳 RAG 评测（824 题，2–15 篇 Wikipedia 文档）。

数据：HF `google/frames-benchmark`，split `test`。
字段：Prompt(问题) / Answer(金标准，可能为 list) / wiki_links / reasoning_types / unanswerable。

两个变体：
- baseline：所有源文档一次性注入，测纯跨文档推理（无工具）。
- socrates：文档 withhold，模型用 request_document 工具迭代请求（受 allowlist 限制），
  是真正的 agentic 检索——最贴合 CommitKV 的「tool-call commit 边界」。

文档来源：DocumentSource 优先读本地缓存，否则走 MediaWiki REST API 取简介(intro)。
评分：accuracy = 金标准答案出现在最终答案里（FRAMES 原版判定）；socrates 额外记录
hops 与 hallucinations（幻觉请求计入日志，不并入 accuracy）。
"""

import os
import re
import urllib.parse
import json

from benchmarks.base import Benchmark, load_local, load_hf
from tools import Tool, ToolRegistry


def _title_from_url(url):
    """https://en.wikipedia.org/wiki/Punxsutawney_Phil -> 'Punxsutawney Phil'"""
    seg = str(url).rstrip("/").split("/")[-1]
    seg = seg.split("#")[0]                    # 去掉 section 锚点片段
    seg = urllib.parse.unquote(seg)
    return seg.replace("_", " ").strip()


class DocumentSource:
    """Wikipedia 文档简介(explaintext)来源，带本地缓存 + MediaWiki 回退。"""

    def __init__(self, cache_dir=None):
        self.cache = {}
        self.cache_dir = cache_dir
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)

    def _cached(self, title):
        if self.cache_dir:
            path = os.path.join(self.cache_dir, title.replace("/", "_") + ".txt")
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as f:
                    return f.read()
        return None

    def _save(self, title, text):
        if self.cache_dir:
            path = os.path.join(self.cache_dir, title.replace("/", "_") + ".txt")
            try:
                with open(path, "w", encoding="utf-8") as f:
                    f.write(text)
            except Exception:
                pass

    def fetch(self, title):
        """取某文档简介；本地缓存命中则直接返回。"""
        title = title.strip()
        if title in self.cache:
            return self.cache[title]
        cached = self._cached(title)
        if cached is not None:
            self.cache[title] = cached
            return cached
        text = self._mediawiki(title)
        if text is not None:
            self._save(title, text)
            self.cache[title] = text
            return text
        return None

    @staticmethod
    def _mediawiki(title):
        try:
            import requests
        except Exception:
            return None
        url = "https://en.wikipedia.org/w/api.php"
        params = {
            "action": "query", "prop": "extracts", "exintro": 1,
            "explaintext": 1, "format": "json", "titles": title,
            "redirects": 1,
        }
        try:
            r = requests.get(url, params=params, timeout=15)
            pages = r.json()["query"]["pages"]
            for p in pages.values():
                return p.get("extract") or None
        except Exception:
            return None
        return None


class FramesBase(Benchmark):
    """基类：共享数据加载。"""
    name = "frames"
    is_tool_calling = True

    def _load_rows(self, data_dir, max_samples):
        local = os.path.join(data_dir, "frames_test.jsonl") if data_dir else None
        rows = load_local(local)
        if rows is None:
            rows = load_hf("google/frames-benchmark", split="test")
        examples = []
        for row in rows:
            q = row.get("Prompt") or row.get("question")
            ans = row.get("Answer") or row.get("answer")
            links = row.get("wiki_links") or []
            if q is None or ans is None:
                continue
            # Answer 可能是 list（多个可接受答案）或 str
            if isinstance(ans, list):
                ans = [str(a) for a in ans]
            else:
                ans = [str(ans)]
            examples.append({"question": q, "answers": ans, "wiki_links": list(links)})
        return self._truncate(examples, max_samples)

    def _match_any(self, pred_text, answers):
        from eval import score_frames
        return max(score_frames(pred_text, a) for a in answers)


class FramesBaseline(FramesBase):
    """FRAMES baseline：文档一次性注入。"""
    name = "frames_baseline"
    is_tool_calling = False

    def load(self, data_dir="", max_samples=-1, source=None):
        self.source = source or DocumentSource()
        return self._load_rows(data_dir, max_samples)

    def build_prompt(self, example):
        docs = []
        for url in example["wiki_links"]:
            title = _title_from_url(url)
            text = self.source.fetch(title)
            if text:
                docs.append(f"[{title}]\n{text}")
        body = "\n\n".join(docs) if docs else "(no documents)"
        return (
            f"Here are the relevant documents:\n\n{body}\n\n"
            f"Query: {example['question']}\n\n"
            "Answer the query. End with exactly one line: Final Answer: <your answer>"
        )

    def evaluate(self, pred_text, example):
        return self._match_any(pred_text, example["answers"])


class FramesSocrates(FramesBase):
    """FRAMES socrates：request_document 迭代检索（agentic）。"""
    name = "frames_socrates"
    is_tool_calling = True

    def __init__(self, cache_dir=None, max_hops=10):
        self.cache_dir = cache_dir
        self.max_hops = max_hops

    def load(self, data_dir="", max_samples=-1):
        self.source = DocumentSource(self.cache_dir)
        return self._load_rows(data_dir, max_samples)

    def build_prompt(self, example):
        allow = {_title_from_url(u).lower() for u in example["wiki_links"]}
        example["_allowlist"] = allow
        example["_hallucinations"] = 0
        example["_hops"] = 0
        return (
            f"Query: {example['question']}\n\n"
            "You do NOT have the documents yet. To answer, request documents one at a time "
            "with the tool request_document[<exact article title>], then reason over the "
            "Observations. When ready, end with exactly one line: Final Answer: <your answer>"
        )

    def build_tools(self, example=None):
        reg = ToolRegistry()

        # 闭包按样本绑定 example，便于统计 hops/hallucinations
        def _request(title):
            ex = example
            norm = str(title).strip().lower()
            ex["_hops"] += 1
            if norm not in ex["_allowlist"]:
                ex["_hallucinations"] += 1
                return "ERROR: that document is not available."
            text = self.source.fetch(str(title).strip())
            if text is None:
                return f"(no content for {title})"
            return f"[{title}]\n{text[:3000]}"

        reg.register(Tool(
            "request_document",
            _request,
            "request a Wikipedia article by exact title",
        ))
        return reg

    def evaluate(self, pred_text, example):
        # 主指标 = accuracy（金标准答案出现）；效率分单独记日志
        return self._match_any(pred_text, example["answers"])


REGISTRY = {
    "frames_baseline": FramesBaseline,
    "frames_socrates": FramesSocrates,
}
