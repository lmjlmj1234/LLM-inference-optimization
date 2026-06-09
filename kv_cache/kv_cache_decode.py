import torch


@torch.no_grad()
def generate_with_kv_cache(model, input_ids: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
    """
    Autoregressive decoding with KV cache.

    Steps:
    1. Prefill once on the full prompt to build cache.
    2. Decode one token at a time using cached K/V.
    """
    generated = input_ids # ← 初始序列：[B, T]

    if max_new_tokens <= 0:
        return generated

    # Prefill on full prompt
    # ==================== 第1步：Prefill（预填充） ====================
    # 一次性计算整个输入序列，构建KV Cache
    logits, kv_cache = model.forward_prefill_with_kv_cache(generated)
    # ↑ 这里计算了"你"和"好"的Key和Value，存入kv_cache
    next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
    generated = torch.cat([generated, next_token], dim=1)
    # ↑ 生成第一个新token
    current_pos = input_ids.shape[1] # ← 当前位置=2（"你"+"好"）

    # Decode remaining tokens one-by-one
    # ==================== 第2步：Decode（解码） ====================
    # 逐个生成剩余的token，利用缓存
    for _ in range(max_new_tokens - 1):
        # ⭐ 核心：只传入新token，利用缓存的历史KV
        logits, kv_cache = model.forward_decode_with_kv_cache(
            input_ids=next_token,# ← 只传入新token [B, 1]
            kv_cache=kv_cache, # ← 复用之前计算的KV Cache
            start_pos=current_pos,
        )
        next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        generated = torch.cat([generated, next_token], dim=1)
        current_pos += 1

    return generated

