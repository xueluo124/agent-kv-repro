"""显存泄漏探测：定位自定义 decode 循环「每步 ~80MB」泄漏的根因。

对比两种加载方式（复刻 model.py 的 _forward/decode_step 手写前向）：
  A) device_map（accelerate 派发，当前 model.py 用）
  B) device_map=None + .to(device)（无 accelerate hook）

用法（容器内 venv_qwen3，用空闲 GPU，避开 GPU1 正在跑的 4096 重跑）：
  python mem_probe.py --device cuda:2 --mode device_map
  python mem_probe.py --device cuda:2 --mode direct
"""

import argparse
import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", default="/workspace/Qwen3-8B")
    p.add_argument("--device", default="cuda:2")
    p.add_argument("--mode", choices=["device_map", "direct"], default="device_map")
    p.add_argument("--steps", type=int, default=200)
    args = p.parse_args()

    # 禁 transformers 5.19 warmup（同 model.py / run_simple.py）
    try:
        import transformers.modeling_utils as _mu
        if hasattr(_mu, "caching_allocator_warmup"):
            _mu.caching_allocator_warmup = lambda *a, **k: None
    except Exception:
        pass

    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.mode == "device_map":
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path, dtype=torch.bfloat16, attn_implementation="eager",
            device_map=args.device).eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path, dtype=torch.bfloat16, attn_implementation="eager").eval()
        model = model.to(args.device)

    tok = AutoTokenizer.from_pretrained(args.model_path)
    dev = torch.device(args.device)

    prompt = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
              "<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n")
    ids = tok(prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(dev)
    pos = torch.arange(0, ids.shape[1], device=dev).unsqueeze(0)

    # prefill（复刻 model.prefill）
    out = model(input_ids=ids, position_ids=pos, use_cache=True, return_dict=True)
    past = out.past_key_values
    logits = out.logits[:, -1, :]
    next_pos = ids.shape[1]

    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated(dev)
    print(f"[{args.mode}] prefill done. allocated={base / 1e6:.1f}MB")

    # decode 循环（复刻 model.decode_step），每 25 步打印
    for step in range(args.steps):
        tok_id = int(torch.argmax(logits, dim=-1).item())
        ids = torch.tensor([[tok_id]], device=dev)
        pos = torch.tensor([[next_pos]], device=dev)
        out = model(input_ids=ids, past_key_values=past, position_ids=pos,
                    use_cache=True, return_dict=True)
        past = out.past_key_values
        logits = out.logits[:, -1, :]
        next_pos += 1
        if (step + 1) % 25 == 0:
            torch.cuda.synchronize()
            alloc = torch.cuda.memory_allocated(dev)
            print(f"  step {step + 1:4d}: allocated={alloc / 1e6:.1f}MB "
                  f"(+{(alloc - base) / 1e6:.1f}MB vs prefill)")

    torch.cuda.synchronize()
    final = torch.cuda.memory_allocated(dev)
    leak = (final - base) / args.steps
    print(f"[{args.mode}] FINAL allocated={final / 1e6:.1f}MB, "
          f"leak ≈ {leak / 1e6:.2f}MB/step")


if __name__ == "__main__":
    main()
