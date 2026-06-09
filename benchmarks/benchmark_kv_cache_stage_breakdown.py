import argparse
import csv
import os
import time

import torch

from models.tiny_transformer import TinyConfig, TinyTransformer
from models.tiny_transformer_v2 import TinyTransformerV2


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="fp16", choices=["fp16", "fp32"])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--seq-lens", type=int, nargs="+", default=[32, 64, 128, 256])
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--vocab-size", type=int, default=32000)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--out-csv", type=str, required=True)
    return parser.parse_args()


def get_dtype(dtype_str: str):
    if dtype_str == "fp16":
        return torch.float16
    if dtype_str == "fp32":
        return torch.float32
    raise ValueError(f"unsupported dtype: {dtype_str}")


def sync_if_needed(device: str):
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def copy_weights_v1_to_v2(model_v1, model_v2):
    model_v2.token_emb.weight.data.copy_(model_v1.token_emb.weight.data)
    model_v2.pos_emb.weight.data.copy_(model_v1.pos_emb.weight.data)

    model_v2.ln_f.weight.data.copy_(model_v1.ln_f.weight.data)
    model_v2.ln_f.bias.data.copy_(model_v1.ln_f.bias.data)
    model_v2.lm_head.weight.data.copy_(model_v1.lm_head.weight.data)

    for b1, b2 in zip(model_v1.blocks, model_v2.layers):
        b2.ln1.weight.data.copy_(b1.ln1.weight.data)
        b2.ln1.bias.data.copy_(b1.ln1.bias.data)
        b2.ln2.weight.data.copy_(b1.ln2.weight.data)
        b2.ln2.bias.data.copy_(b1.ln2.bias.data)

        b2.attn.q_proj.weight.data.copy_(b1.attn.q_proj.weight.data)
        b2.attn.k_proj.weight.data.copy_(b1.attn.k_proj.weight.data)
        b2.attn.v_proj.weight.data.copy_(b1.attn.v_proj.weight.data)
        b2.attn.out_proj.weight.data.copy_(b1.attn.out_proj.weight.data)

        b2.mlp.fc1.weight.data.copy_(b1.mlp.fc1.weight.data)
        b2.mlp.fc2.weight.data.copy_(b1.mlp.fc2.weight.data)


@torch.no_grad()
def measure_v1_once(model, input_ids, max_new_tokens, device):
    model.eval()

    sync_if_needed(device)
    t0 = time.perf_counter()
    logits, kv_cache = model.forward_prefill_with_kv_cache(input_ids)
    sync_if_needed(device)
    t1 = time.perf_counter()

    next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
    start_pos = input_ids.shape[1]

    sync_if_needed(device)
    t2 = time.perf_counter()
    for _ in range(max_new_tokens):
        logits, kv_cache = model.forward_decode_with_kv_cache(
            input_ids=next_token,
            kv_cache=kv_cache,
            start_pos=start_pos,
        )
        next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        start_pos += 1
    sync_if_needed(device)
    t3 = time.perf_counter()

    prefill_s = t1 - t0
    decode_s = t3 - t2
    total_s = t3 - t0
    return prefill_s, decode_s, total_s


@torch.no_grad()
def measure_v2_once(model, input_ids, max_new_tokens, device):
    model.eval()

    B, T = input_ids.shape
    total_len = T + max_new_tokens
    dtype = model.token_emb.weight.dtype

    kv_cache = model.init_kv_cache(
        batch_size=B,
        max_seq_len=total_len,
        device=input_ids.device,
        dtype=dtype,
    )

    sync_if_needed(device)
    t0 = time.perf_counter()
    logits, kv_cache = model.forward_prefill(
        input_ids=input_ids,
        kv_cache=kv_cache,
        start_pos=0,
    )
    sync_if_needed(device)
    t1 = time.perf_counter()

    next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
    start_pos = T

    sync_if_needed(device)
    t2 = time.perf_counter()
    for _ in range(max_new_tokens):
        logits, kv_cache = model.forward_decode(
            input_ids=next_token,
            kv_cache=kv_cache,
            start_pos=start_pos,
        )
        next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        start_pos += 1
    sync_if_needed(device)
    t3 = time.perf_counter()

    prefill_s = t1 - t0
    decode_s = t3 - t2
    total_s = t3 - t0
    return prefill_s, decode_s, total_s


def average_measure(measure_fn, warmup, repeat):
    for _ in range(warmup):
        measure_fn()

    prefill_list = []
    decode_list = []
    total_list = []

    for _ in range(repeat):
        prefill_s, decode_s, total_s = measure_fn()
        prefill_list.append(prefill_s)
        decode_list.append(decode_s)
        total_list.append(total_s)

    return (
        sum(prefill_list) / len(prefill_list),
        sum(decode_list) / len(decode_list),
        sum(total_list) / len(total_list),
    )


def main():
    args = parse_args()
    dtype = get_dtype(args.dtype)

    config = TinyConfig(
        vocab_size=args.vocab_size,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        max_seq_len=max(args.seq_lens) + args.max_new_tokens + 8,
    )

    model_v1 = TinyTransformer(config).to(args.device, dtype=dtype).eval()
    model_v2 = TinyTransformerV2(config).to(args.device, dtype=dtype).eval()
    copy_weights_v1_to_v2(model_v1, model_v2)

    rows = []

    for batch_size in args.batch_sizes:
        for seq_len in args.seq_lens:
            print(
                f"[INFO] batch={batch_size}, seq_len={seq_len}, max_new_tokens={args.max_new_tokens}",
                flush=True,
            )

            input_ids = torch.randint(
                low=0,
                high=args.vocab_size,
                size=(batch_size, seq_len),
                device=args.device,
                dtype=torch.long,
            )

            v1_prefill_s, v1_decode_s, v1_total_s = average_measure(
                measure_fn=lambda: measure_v1_once(
                    model_v1, input_ids, args.max_new_tokens, args.device
                ),
                warmup=args.warmup,
                repeat=args.repeat,
            )

            v2_prefill_s, v2_decode_s, v2_total_s = average_measure(
                measure_fn=lambda: measure_v2_once(
                    model_v2, input_ids, args.max_new_tokens, args.device
                ),
                warmup=args.warmup,
                repeat=args.repeat,
            )

            sum_v1 = v1_prefill_s + v1_decode_s
            sum_v2 = v2_prefill_s + v2_decode_s

            rows.append({
                "batch_size": batch_size,
                "seq_len": seq_len,
                "max_new_tokens": args.max_new_tokens,
                "v1_prefill_ms": v1_prefill_s * 1000,
                "v1_decode_ms": v1_decode_s * 1000,
                "v1_total_ms": v1_total_s * 1000,
                "v2_prefill_ms": v2_prefill_s * 1000,
                "v2_decode_ms": v2_decode_s * 1000,
                "v2_total_ms": v2_total_s * 1000,
                "sum_v1_prefill_decode_ms": sum_v1 * 1000,
                "sum_v2_prefill_decode_ms": sum_v2 * 1000,
                "speedup_total_v2_vs_v1": (v1_total_s / v2_total_s) if v2_total_s > 0 else 0.0,
                "speedup_prefill_v2_vs_v1": (v1_prefill_s / v2_prefill_s) if v2_prefill_s > 0 else 0.0,
                "speedup_decode_v2_vs_v1": (v1_decode_s / v2_decode_s) if v2_decode_s > 0 else 0.0,
            })

    out_dir = os.path.dirname(args.out_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with open(args.out_csv, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "batch_size",
                "seq_len",
                "max_new_tokens",
                "v1_prefill_ms",
                "v1_decode_ms",
                "v1_total_ms",
                "v2_prefill_ms",
                "v2_decode_ms",
                "v2_total_ms",
                "sum_v1_prefill_decode_ms",
                "sum_v2_prefill_decode_ms",
                "speedup_total_v2_vs_v1",
                "speedup_prefill_v2_vs_v1",
                "speedup_decode_v2_vs_v1",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nsaved to {args.out_csv}", flush=True)


if __name__ == "__main__":
    main()
