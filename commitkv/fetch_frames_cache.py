"""从 hf-mirror 下载 wikimedia/wikipedia 的 Parquet 分片，抽取 FRAMES 文章的 intro。

改用 requests（Accept-Encoding: identity，绕开 httpx2 brotli 解压 bug + 慢）+
pyarrow 过滤，比 datasets 流式扫描快得多（~38 min vs 60h）。

缓存格式对齐 frames.py 的 DocumentSource._cached：<cache_dir>/<title(/)→_>.txt，
内容为文章 lead（第一个 \n\n== 之前）。
"""
import os
import json
import urllib.parse
import requests
import pyarrow.parquet as pq
import pyarrow.compute as pc
import pyarrow as pa

HDR = {"Accept-Encoding": "identity"}
DATA = "/workspace/commitkv/data/frames_test.jsonl"
CACHE = "/workspace/commitkv/frames_cache"
TMP = "/workspace/commitkv/_shard.parquet"

# ---- 提取唯一标题 ----
titles = set()
for line in open(DATA, encoding="utf-8"):
    row = json.loads(line)
    for u in row.get("wiki_links", []):
        seg = str(u).rstrip("/").split("/")[-1]
        seg = urllib.parse.unquote(seg)
        titles.add(seg.replace("_", " ").strip())
titles = {t for t in titles if t}
titles_pa = pa.array(list(titles))
print(f"需取 {len(titles)} 篇唯一文章 -> {CACHE}", flush=True)
os.makedirs(CACHE, exist_ok=True)

# ---- 分片 URL（huggingface.co → hf-mirror.com）----
r = requests.get(
    "https://hf-mirror.com/api/datasets/wikimedia/wikipedia/parquet/20231101.en/train",
    headers=HDR, timeout=60)
shards = [u.replace("huggingface.co", "hf-mirror.com") for u in r.json()]
print(f"共 {len(shards)} 个分片", flush=True)

found = 0
for si, url in enumerate(shards, 1):
    # 下载分片
    with requests.get(url, stream=True, headers=HDR, timeout=300) as resp:
        resp.raise_for_status()
        with open(TMP, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8 * 1024 * 1024):
                f.write(chunk)
    # 解析 + 过滤 + 存 lead
    pf = pq.ParquetFile(TMP)
    for batch in pf.iter_batches(batch_size=10000, columns=["title", "text"]):
        mask = pc.is_in(batch["title"], titles_pa)
        matched = batch.filter(mask)
        for t, txt in zip(matched["title"].to_pylist(), matched["text"].to_pylist()):
            intro = txt.split("\n\n==")[0].strip()
            fname = os.path.join(CACHE, t.replace("/", "_") + ".txt")
            with open(fname, "w", encoding="utf-8") as f:
                f.write(intro)
            found += 1
    os.remove(TMP)
    print(f"[{si}/{len(shards)}] 累计 {found}/{len(titles)} 篇", flush=True)
    if found >= len(titles):
        print("已找全，提前结束", flush=True)
        break

print(f"完成：缓存 {found}/{len(titles)} 篇到 {CACHE}", flush=True)
