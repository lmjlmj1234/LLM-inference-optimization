import torch


@torch.no_grad()
def generate_kv_cache_v2(model, input_ids, max_new_tokens: int):
    model.eval()
    device = input_ids.device
    bsz, prompt_len = input_ids.shape
    total_len = prompt_len + max_new_tokens

    max_seq_len = model.config.max_seq_len
    assert total_len <= max_seq_len, (
        f"total length {total_len} exceeds model.config.max_seq_len={max_seq_len}"
    )

    num_layers = model.config.num_layers
    num_heads = model.config.num_heads
    hidden_size = model.config.hidden_size
    head_dim = hidden_size // num_heads
    dtype = model.token_emb.weight.dtype

    # 预分配 KV cache
    kv_cache = []
    for _ in range(num_layers):
        k_cache = torch.empty(
            bsz, num_heads, total_len, head_dim,
            device=device, dtype=dtype
        )
        v_cache = torch.empty(
            bsz, num_heads, total_len, head_dim,
            device=device, dtype=dtype
        )
        kv_cache.append((k_cache, v_cache))

    generated = input_ids

    # prefill：一次性把 prompt 写入 cache
    logits, kv_cache = model(
        input_ids,
        kv_cache=kv_cache,
        start_pos=0,
    )

    next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
    generated = torch.cat([generated, next_token], dim=1)

    # decode：每次只喂一个 token
    for step in range(1, max_new_tokens):
        cur_pos = prompt_len + step - 1

        logits, kv_cache = model(
            next_token,
            kv_cache=kv_cache,
            start_pos=cur_pos,
        )

        next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        generated = torch.cat([generated, next_token], dim=1)

    return generated
