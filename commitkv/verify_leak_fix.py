"""验证泄漏修复：走真实 QwenAgentModel.prefill/decode_step 200 步，监控显存。

用法（容器内，CUDA_VISIBLE_DEVICES=2 指定空闲 GPU）：
    cd /workspace/commitkv
    CUDA_VISIBLE_DEVICES=2 python verify_leak_fix.py
"""
import torch

from config import Config
from model import QwenAgentModel
from agent import conversation_start


def main():
    cfg = Config(model_path="/workspace/Qwen3-8B", attn_implementation="eager",
                 device_map="cuda:0")   # 配合 CUDA_VISIBLE_DEVICES 切到物理空闲卡
    model = QwenAgentModel(cfg)
    s = model.new_session()

    prompt = conversation_start("You are a helpful assistant.", "What is 2+2?")
    logits = model.prefill(prompt, s)

    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    print(f"prefill done. allocated={base / 1e6:.1f}MB  resident={s.num_resident}")

    for step in range(200):
        tok_id = int(torch.argmax(logits, dim=-1).item())
        logits = model.decode_step(tok_id, s)
        if (step + 1) % 50 == 0:
            torch.cuda.synchronize()
            alloc = torch.cuda.memory_allocated()
            print(f"  step {step + 1:4d}: allocated={alloc / 1e6:.1f}MB "
                  f"(+{(alloc - base) / 1e6:.1f}MB)  resident={s.num_resident}")

    torch.cuda.synchronize()
    final = torch.cuda.memory_allocated()
    print(f"[QwenAgentModel] FINAL allocated={final / 1e6:.1f}MB, "
          f"200-step growth={(final - base) / 1e6:.1f}MB  (应 ~30MB 为正常 KV cache)")


if __name__ == "__main__":
    main()
