"""下载 Qwen/Qwen3-8B 到 /workspace/Qwen3-8B。

用 requests + Accept-Encoding: identity，绕开 huggingface_hub/httpx2 的解压 bug
（`TypeError: process() takes no keyword arguments`）。hf-mirror 直连。
"""
import os
import requests

BASE = "https://hf-mirror.com"
REPO = "Qwen/Qwen3-8B"
OUT = "/workspace/Qwen3-8B"
HDR = {"Accept-Encoding": "identity"}

os.makedirs(OUT, exist_ok=True)

# 1) 文件清单
r = requests.get(f"{BASE}/api/models/{REPO}", headers=HDR, timeout=60)
r.raise_for_status()
files = [s["rfilename"] for s in r.json()["siblings"]]
print(f"共 {len(files)} 个文件", flush=True)

# 2) 逐个下载（大文件流式）
for i, fname in enumerate(files, 1):
    url = f"{BASE}/{REPO}/resolve/main/{fname}"
    dst = os.path.join(OUT, fname)
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        print(f"[{i}/{len(files)}] 跳过已存在 {fname}", flush=True)
        continue
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with requests.get(url, stream=True, headers=HDR, timeout=120) as resp:
        resp.raise_for_status()
        with open(dst, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8 * 1024 * 1024):
                f.write(chunk)
    print(f"[{i}/{len(files)}] {fname}: {os.path.getsize(dst)/1e6:.1f}MB", flush=True)

print("全部下载完成", flush=True)
