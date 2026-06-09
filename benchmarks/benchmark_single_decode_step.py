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
    parser.add_argument("--vocab-size", type=int, default=32000)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=20)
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


def measure(fn, warmup: int, repeat: int, device: str):
    for _ in range(warmup):
        fn()
    sync_if_needed(device)

    times = []
    for _ in range(repeat):
        sync_if_needed(device)
        t0 = time.perf_counter()
        fn()
        sync_if_needed(device)
        t1 = time.perf_counter()
        times.append(t1 - t0)
    return sum(times) / len(times)


def init_v2_cache(model, batch_size, total_len, device, dtype):
    num_layers = model.config.num_layers
    num_heads = model.config.num_heads
    hidden_size = model.config.hidden_size
    head_dim = hidden_size // num_heads

    kv_cache = []
    for _ in range(num_layers):
        k_cache = torch.empty(
            batch_size, num_heads, total_len, head_dim,
            device=device, dtype=dtype
        )
        v_cache = torch.empty(
            batch_size, num_heads, total_len, head_dim,
            device=device, dtype=dtype
        )
        kv_cache.append((k_cache, v_cache))
    return kv_cache


@torch.no_grad()
def prepare_v1_state(model, input_ids):
    model.eval()
    logits, kv_cache = model.forward_prefill_with_kv_cache(input_ids)
    next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
    start_pos = input_ids.shape[1]
    return next_token, kv_cache, start_pos


@torch.no_grad()
def run_v1_single_decode_step(model, next_token, kv_cache, start_pos):
    logits, new_kv_cache = model.forward_decode_with_kv_cache(
        input_ids=next_token,
        kv_cache=kv_cache,
        start_pos=start_pos,
    )
    return logits, new_kv_cache


@torch.no_grad()
def prepare_v2_state(model, input_ids, total_len):
    model.eval()
    bsz = input_ids.shape[0]
    device = input_ids.device
    dtype = model.token_emb.weight.dtype

    kv_cache = init_v2_cache(
        model=model,
        batch_size=bsz,
        total_len=total_len,
        device=device,
        dtype=dtype,
    )

    logits, kv_cache = model(
        input_ids,
        kv_cache=kv_cache,
        start_pos=0,
    )
    next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
    start_pos = input_ids.shape[1]
    return next_token, kv_cache, start_pos


@torch.no_grad()
def run_v2_single_decode_step(model, next_token, kv_cache, start_pos):
    logits, new_kv_cache = model(
        next_token,
        kv_cache=kv_cache,
        start_pos=start_pos,
    )
    return logits, new_kv_cache


def measure_single_decode_only(prepare_fn, decode_fn, warmup: int, repeat: int, device: str):
    for _ in range(warmup):
        prepared = prepare_fn()
        sync_if_needed(device)
        decode_fn(*prepared)
    sync_if_needed(device)

    times = []
    for _ in range(repeat):
        prepared = prepare_fn()
        sync_if_needed(device)
        t0 = time.perf_counter()
        decode_fn(*prepared)
        sync_if_needed(device)
        t1 = time.perf_counter()
        times.append(t1 - t0)
    return sum(times) / len(times)


def main():
    args = parse_args()
    dtype = get_dtype(args.dtype)

    config = TinyConfig(
        vocab_size=args.vocab_size,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        max_seq_len=max(args.seq_lens) + 8,
    )

    model_v1 = TinyTransformer(config).to(args.device, dtype=dtype).eval()
    model_v2 = TinyTransformerV2(config).to(args.device, dtype=dtype).eval()

    rows = []

    for batch_size in args.batch_sizes:
        for seq_len in args.seq_lens:
            total_len = seq_len + 1
            print(f"[INFO] batch={batch_size}, seq_len={seq_len}", flush=True)

            input_ids = torch.randint(
                low=0,
                high=args.vocab_size,
                size=(batch_size, seq_len),
                device=args.device,
                dtype=torch.long,
            )

            v1_single_decode_s = measure_single_decode_only(
                prepare_fn=lambda: prepare_v1_state(model_v1, input_ids),
                decode_fn=lambda next_token, kv_cache, start_pos: run_v1_single_decode_step(
                    model_v1, next_token, kv_cache, start_pos
                ),
                warmup=args.warmup,
                repeat=args.repeat,
                device=args.device,
            )

            v2_single_decode_s = measure_single_decode_only(
                prepare_fn=lambda: prepare_v2_state(model_v2, input_ids, total_len),
                decode_fn=lambda next_token, kv_cache, start_pos: run_v2_single_decode_step(
                    model_v2, next_token, kv_cache, start_pos
                ),
                warmup=args.warmup,
                repeat=args.repeat,
                device=args.device,
            )

            rows.append({
                "batch_size": batch_size,
                "seq_len": seq_len,
                "v1_single_decode_ms": v1_single_decode_s * 1000,
                "v2_single_decode_ms": v2_single_decode_s * 1000,
                "speedup_v2_vs_v1": (v1_single_decode_s / v2_single_decode_s) if v2_single_decode_s > 0 else 0.0,
            })

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    with open(args.out_csv, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "batch_size",
                "seq_len",
                "v1_single_decode_ms",
                "v2_single_decode_ms",
                "speedup_v2_vs_v1",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nsaved to {args.out_csv}", flush=True)


if __name__ == "__main__":
    main()
