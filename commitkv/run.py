"""Benchmark 复现入口。

用法（容器内 venv_qwen3）：
    cd /workspace/commitkv
    python run.py --method fullkv    --benchmark gpqa   --budget 4096 --max_samples 20
    python run.py --method commitkv  --benchmark frames_socrates --budget 2048
    python run.py --method snapkv    --benchmark math500 --budget 4096

输出：results/{benchmark}_{method}_b{budget}.json，含 accuracy、每样本 wall-clock、
峰值 KV 长度、eviction 次数等（对齐论文三大指标：准确率 / 峰值 KV 显存 / wall-clock）。
"""

import argparse
import json
import os
import time

from config import Config
from benchmarks import get_benchmark
from model import QwenAgentModel
from agent import run_agent


def main():
    p = argparse.ArgumentParser(description="CommitKV / SnapKV / FullKV benchmark 复现")
    p.add_argument("--method", choices=["fullkv", "snapkv", "commitkv", "agentkv"], required=True)
    p.add_argument("--benchmark", required=True,
                   help="gpqa / math500 / frames_baseline / frames_socrates / bamboogle / aime25")
    p.add_argument("--budget", type=int, default=4096)
    p.add_argument("--max_samples", type=int, default=-1)
    p.add_argument("--max_new_tokens", type=int, default=4096)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--model_path", default="/workspace/Qwen3-8B")
    p.add_argument("--data_dir", default="", help="本地 JSONL 数据目录")
    p.add_argument("--out_dir", default="results")
    p.add_argument("--frames_cache", default="", help="FRAMES 文档本地缓存目录")
    args = p.parse_args()

    cfg = Config(
        method=args.method,
        benchmark=args.benchmark,
        kv_budget=args.budget,
        max_samples=args.max_samples,
        max_new_tokens=args.max_new_tokens,
        model_path=args.model_path,
        data_dir=args.data_dir,
        out_dir=args.out_dir,
    )
    cfg.device_map = args.device

    benchmark = get_benchmark(args.benchmark)
    if args.benchmark == "frames_socrates" and args.frames_cache:
        benchmark.cache_dir = args.frames_cache
    examples = benchmark.load(cfg.data_dir, cfg.max_samples)
    print(f"[{args.benchmark}] {len(examples)} samples | method={args.method} | budget={args.budget}")

    model = QwenAgentModel(cfg)

    results = []
    for idx, ex in enumerate(examples):
        t0 = time.time()
        r = run_agent(model, benchmark, ex, cfg)
        r["wall_clock"] = round(time.time() - t0, 2)
        r["score"] = float(benchmark.evaluate(r["pred_answer"], ex))
        r["idx"] = idx
        results.append(r)
        print(f"  [{idx}/{len(examples)}] score={r['score']} turns={r['num_turns']} "
              f"peak_kv={r['peak_resident']} evict={r['num_evictions']} wall={r['wall_clock']}s")

    acc = sum(r["score"] for r in results) / len(results) if results else 0.0
    avg_peak = sum(r["peak_resident"] for r in results) / len(results) if results else 0
    print(f"\nACCURACY = {acc:.4f}  (avg peak KV len = {avg_peak:.0f})")

    os.makedirs(cfg.out_dir, exist_ok=True)
    out_path = os.path.join(cfg.out_dir, f"{args.benchmark}_{args.method}_b{args.budget}.json")
    payload = {
        "benchmark": args.benchmark,
        "method": args.method,
        "budget": args.budget,
        "model": args.model_path,
        "accuracy": acc,
        "avg_peak_kv_len": avg_peak,
        "n_samples": len(results),
        "results": results,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"saved -> {out_path}")


if __name__ == "__main__":
    main()
