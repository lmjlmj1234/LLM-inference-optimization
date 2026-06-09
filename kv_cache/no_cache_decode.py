import torch


@torch.no_grad()
def generate_no_cache(model, input_ids: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
    """
    Naive autoregressive decoding without KV cache.
    Recomputes the full sequence every step.
    """
    generated = input_ids # ← 初始序列：[B, T]

    for _ in range(max_new_tokens):   # ← 生成N个新token
        # ⚠️ 问题：每次都重新计算整个序列！
        logits = model(generated)
        next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        generated = torch.cat([generated, next_token], dim=1) # ← 序列越来越长

    return generated

