import argparse
import csv
import os
import sys
import time
from pathlib import Path

import torch

# Make project root importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from kv_cache.kv_cache_decode import generate_with_kv_cache
from kv_cache.no_cache_decode import generate_no_cache
from models.tiny_transformer import TinyConfig, TinyTransformer


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark no-cache vs KV-cache decode")
    parser.add_argument("--dtype", type=str, default="fp16", choices=["fp16", "fp32"])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--seq-lens", type=int, nargs="+", default=[32, 64, 128, 256])
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--vocab-size", type=int, default=32000)
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--out-csv", type=str, default="benchmarks/kv_cache_comparison.csv")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def get_torch_dtype(dtype_str: str):
    if dtype_str == "fp16":
        return torch.float16
    if dtype_str == "fp32":
        return torch.float32
    raise ValueError(f"Unsupported dtype: {dtype_str}")

#测量AI读懂"输入"的时间
def benchmark_prefill(model, input_ids, warmup, repeat):
    for _ in range(warmup):
        _ = model(input_ids)
    torch.cuda.synchronize()

    times = []
    for _ in range(repeat):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = model(input_ids)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000.0)
    return sum(times) / len(times)


def benchmark_decode_fn(fn, model, input_ids, max_new_tokens, warmup, repeat):
    for _ in range(warmup):
        _ = fn(model, input_ids, max_new_tokens)
    torch.cuda.synchronize()

    times = []
    for _ in range(repeat):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = fn(model, input_ids, max_new_tokens)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        times.append(t1 - t0)
    return sum(times) / len(times)


def main():
    args = parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Please run on a CUDA-enabled environment.")

    torch.manual_seed(args.seed)

    dtype = get_torch_dtype(args.dtype)
    device = torch.device("cuda")
    # 创建AI模型的配置
    config = TinyConfig(
        vocab_size=args.vocab_size,
        max_seq_len=args.max_seq_len,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        dtype=dtype,
    )
    # 创建AI模型
    model = TinyTransformer(config).to(device=device)
    if dtype == torch.float16:
        model = model.half()
    model.eval()

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)

    rows = []

    print("Running KV-cache benchmark...")
    print(f"dtype={args.dtype}, batch_sizes={args.batch_sizes}, seq_lens={args.seq_lens}, max_new_tokens={args.max_new_tokens}")

    for batch_size in args.batch_sizes:
        for seq_len in args.seq_lens:
            if seq_len + args.max_new_tokens > args.max_seq_len:
                print(f"Skipping batch={batch_size}, seq={seq_len}: exceeds max_seq_len")
                continue
             # 创建测试输入（随机生成一些文字）
            input_ids = torch.randint(
                low=0,
                high=args.vocab_size,
                size=(batch_size, seq_len),
                device=device,
                dtype=torch.long,
            )

            torch.cuda.reset_peak_memory_stats(device)
            # 1️⃣ 测量Prefill时间 
            prefill_ms = benchmark_prefill(model, input_ids, args.warmup, args.repeat)
            # 2️⃣ 测量无KV Cache的Decode时间，没有利用KV Cache
            no_cache_s = benchmark_decode_fn(
                generate_no_cache, model, input_ids, args.max_new_tokens, args.warmup, args.repeat
            )
            # 3️⃣ 测量有KV Cache的Decode时间
            kv_cache_s = benchmark_decode_fn(
                generate_with_kv_cache, model, input_ids, args.max_new_tokens, args.warmup, args.repeat
            )

            total_tokens = batch_size * args.max_new_tokens # ← 总共生成了多少字
            # 计算每秒能生成多少字
            no_cache_tps = total_tokens / no_cache_s
            kv_cache_tps = total_tokens / kv_cache_s
            # 计算生成每个字需要多少时间（TPOT）
            no_cache_tpot_ms = (no_cache_s / args.max_new_tokens) * 1000.0
            kv_cache_tpot_ms = (kv_cache_s / args.max_new_tokens) * 1000.0
            # 计算速度提升倍数
            speedup = no_cache_s / kv_cache_s if kv_cache_s > 0 else float("inf")

            peak_alloc_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            peak_reserved_mb = torch.cuda.max_memory_reserved(device) / (1024 ** 2)

            row = {
                "dtype": args.dtype,
                "batch": batch_size,
                "seq_len": seq_len,
                "new_tokens": args.max_new_tokens,
                "prefill_ms": round(prefill_ms, 3),
                "no_cache_decode_s": round(no_cache_s, 4),
                "kv_cache_decode_s": round(kv_cache_s, 4),
                "no_cache_tokens_s": round(no_cache_tps, 2),
                "kv_cache_tokens_s": round(kv_cache_tps, 2),
                "no_cache_tpot_ms": round(no_cache_tpot_ms, 3),
                "kv_cache_tpot_ms": round(kv_cache_tpot_ms, 3),
                "speedup_vs_no_cache": round(speedup, 3),
                "peak_alloc_MB": round(peak_alloc_mb, 1),
                "peak_reserved_MB": round(peak_reserved_mb, 1),
            }
            rows.append(row)

            print(row)

    fieldnames = [
        "dtype",
        "batch",
        "seq_len",
        "new_tokens",
        "prefill_ms",
        "no_cache_decode_s",
        "kv_cache_decode_s",
        "no_cache_tokens_s",
        "kv_cache_tokens_s",
        "no_cache_tpot_ms",
        "kv_cache_tpot_ms",
        "speedup_vs_no_cache",
        "peak_alloc_MB",
        "peak_reserved_MB",
    ]

    with open(args.out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved results to: {args.out_csv}")


if __name__ == "__main__":
    main()
