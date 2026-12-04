"""FullKV 基线 runner（用 model.generate()，绕过自定义 decode 循环）。

自定义 decode 循环（model.py 的 prefill/decode_step + 显式 position_ids）在
transformers 5.19 + device_map 下有显存泄漏，故 fullkv 基线用 generate() 标准路径跑。
snapkv/commitkv 仍需修自定义循环后再接。

用法（容器内 venv_qwen3）：
    cd /workspace/commitkv
    python run_simple.py --benchmark math500 --max_samples 300 --data_dir data
"""

import argparse
import json
import os
import time

import torch

from config import Config
from benchmarks import get_benchmark


def build_prompt(benchmark, example):
    system = ("You are a helpful assistant. Solve the problem and give the final "
              "answer inside \\boxed{...}.")
    user = benchmark.build_prompt(example)
    return (f"<|im_start|>system\n{system}<|im_end|>\n"
            f"<|im_start|>user\n{user}<|im_end|>\n"
            f"<|im_start|>assistant\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--benchmark", default="math500")
    p.add_argument("--max_samples", type=int, default=300)
    p.add_argument("--model_path", default="/workspace/Qwen3-8B")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--out_dir", default="results")
    p.add_argument("--max_new_tokens", type=int, default=4096)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    cfg = Config(model_path=args.model_path, benchmark=args.benchmark)
    cfg.device_map = args.device          # 单卡 29.4G；换空闲卡（如 GPU1）时用 --device cuda:1

    # 禁用 warmup（同 model.py）
    try:
        import transformers.modeling_utils as _mu
        if hasattr(_mu, "caching_allocator_warmup"):
            _mu.caching_allocator_warmup = lambda *a, **k: None
    except Exception:
        pass

    from transformers import AutoModelForCausalLM, AutoTokenizer
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_path, dtype=torch.bfloat16, attn_implementation="eager",
        device_map=cfg.device_map, max_memory=cfg.max_memory).eval()
    tok = AutoTokenizer.from_pretrained(cfg.model_path)
    device = model.device

    benchmark = get_benchmark(args.benchmark)
    examples = benchmark.load(args.data_dir, args.max_samples)
    print(f"[{args.benchmark}] {len(examples)} samples | fullkv")

    results = []
    for idx, ex in enumerate(examples):
        prompt = build_prompt(benchmark, ex)
        ids = tok(prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
        t0 = time.time()
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=args.max_new_tokens,
                                 do_sample=False, use_cache=True)
        gen_ids = out[0][ids.shape[1]:]
        text = tok.decode(gen_ids, skip_special_tokens=True)
        score = float(benchmark.evaluate(text, ex))
        r = {"idx": idx, "score": score, "wall_clock": round(time.time() - t0, 2),
             "n_gen": len(gen_ids)}
        results.append(r)
        print(f"  [{idx}/{len(examples)}] score={score} gen={len(gen_ids)} wall={r['wall_clock']}s")

    acc = sum(r["score"] for r in results) / len(results) if results else 0.0
    print(f"\nACCURACY = {acc:.4f}")

    os.makedirs(cfg.out_dir, exist_ok=True)
    out_path = os.path.join(cfg.out_dir, f"{args.benchmark}_fullkv_{args.max_new_tokens}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"benchmark": args.benchmark, "method": "fullkv",
                   "accuracy": acc, "n": len(results), "results": results},
                  f, ensure_ascii=False, indent=2)
    print(f"saved -> {out_path}")


if __name__ == "__main__":
    main()
