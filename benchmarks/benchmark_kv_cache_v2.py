import argparse
import csv
import time

import torch

from models.tiny_transformer import TinyConfig, TinyTransformer
from models.tiny_transformer_v2 import TinyTransformerV2
from kv_cache.no_cache_decode import generate_no_cache
from kv_cache.kv_cache_decode import generate_with_kv_cache
from kv_cache.kv_cache_decode_v2 import generate_kv_cache_v2


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtype", type=str, default="fp16", choices=["fp16", "fp32"])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--seq-lens", type=int, nargs="+", default=[32, 64, 128, 256])
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--vocab-size", type=int, default=32000)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--out-csv", type=str, default="")
    return parser.parse_args()


def get_dtype(dtype_str):
    if dtype_str == "fp16":
        return torch.float16
    return torch.float32


def measure(fn, warmup=3, repeat=10):
    for _ in range(warmup):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    times = []
    for _ in range(repeat):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        times.append(t1 - t0)
    return sum(times) / len(times)


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = get_dtype(args.dtype)

    rows = []

    for batch in args.batch_sizes:
        for seq_len in args.seq_lens:
            total_len = seq_len + args.max_new_tokens
            assert total_len <= args.max_seq_len, (
                f"seq_len + max_new_tokens = {total_len} exceeds max_seq_len={args.max_seq_len}"
            )

            input_ids = torch.randint(0, args.vocab_size, (batch, seq_len), device=device)

            config = TinyConfig(
                vocab_size=args.vocab_size,
                max_seq_len=args.max_seq_len,
                hidden_size=args.hidden_size,
                num_layers=args.num_layers,
                num_heads=args.num_heads,
                dtype=dtype,
            )
            model_v1 = TinyTransformer(config).to(device=device, dtype=dtype)
            model_v2 = TinyTransformerV2(config).to(device=device, dtype=dtype)


            if dtype == torch.float16:
                model_v1 = model_v1.half()
                model_v2 = model_v2.half()

            model_v1.eval()
            model_v2.eval()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

            no_cache_time = measure(
                lambda: generate_no_cache(model_v1, input_ids, args.max_new_tokens),
                warmup=args.warmup,
                repeat=args.repeat,
            )

            v1_cache_time = measure(
                lambda: generate_with_kv_cache(model_v1, input_ids, args.max_new_tokens),
                warmup=args.warmup,
                repeat=args.repeat,
            )

            v2_cache_time = measure(
                lambda: generate_kv_cache_v2(model_v2, input_ids, args.max_new_tokens),
                warmup=args.warmup,
                repeat=args.repeat,
            )

            if torch.cuda.is_available():
                peak_alloc = torch.cuda.max_memory_allocated() / (1024 ** 2)
                peak_reserved = torch.cuda.max_memory_reserved() / (1024 ** 2)
            else:
                peak_alloc = 0.0
                peak_reserved = 0.0

            no_cache_tokens_s = (batch * args.max_new_tokens) / no_cache_time
            v1_cache_tokens_s = (batch * args.max_new_tokens) / v1_cache_time
            v2_cache_tokens_s = (batch * args.max_new_tokens) / v2_cache_time

            row = {
                "dtype": args.dtype,
                "batch": batch,
                "seq_len": seq_len,
                "new_tokens": args.max_new_tokens,
                "no_cache_decode_s": round(no_cache_time, 4),
                "v1_cache_decode_s": round(v1_cache_time, 4),
                "v2_cache_decode_s": round(v2_cache_time, 4),
                "no_cache_tokens_s": round(no_cache_tokens_s, 2),
                "v1_cache_tokens_s": round(v1_cache_tokens_s, 2),
                "v2_cache_tokens_s": round(v2_cache_tokens_s, 2),
                "v1_speedup_vs_no_cache": round(no_cache_time / v1_cache_time, 3),
                "v2_speedup_vs_no_cache": round(no_cache_time / v2_cache_time, 3),
                "v2_speedup_vs_v1": round(v1_cache_time / v2_cache_time, 3),
                "peak_alloc_MB": round(peak_alloc, 1),
                "peak_reserved_MB": round(peak_reserved, 1),
            }
            rows.append(row)
            print(row)

    if args.out_csv:
        with open(args.out_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"saved to {args.out_csv}")


if __name__ == "__main__":
    main()
