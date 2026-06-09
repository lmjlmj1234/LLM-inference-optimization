import argparse
import csv
import os
import sys
import time
from copy import deepcopy

import torch

# 把项目根目录加入 Python 搜索路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.tiny_transformer import TinyConfig, TinyTransformer


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark V1 TinyTransformer stage breakdown: eager vs torch.compile"
    )

    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--dtype",
        type=str,
        default="float16",
        choices=["float16", "bfloat16", "float32"],
    )

    parser.add_argument("--vocab_size", type=int, default=32000)
    parser.add_argument("--max_seq_len", type=int, default=1024)
    parser.add_argument("--hidden_size", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--num_heads", type=int, default=4)

    parser.add_argument("--batch_sizes", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--seq_lens", type=int, nargs="+", default=[128, 256, 512])
    parser.add_argument("--max_new_tokens", type=int, default=128)

    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=10)

    parser.add_argument("--compile_mode", type=str, default="reduce-overhead")
    parser.add_argument("--output_csv", type=str, required=True)

    return parser.parse_args()


def get_dtype(dtype_str: str) -> torch.dtype:
    if dtype_str == "float16":
        return torch.float16
    if dtype_str == "bfloat16":
        return torch.bfloat16
    if dtype_str == "float32":
        return torch.float32
    raise ValueError(f"Unsupported dtype: {dtype_str}")


def sync_if_needed(device: str):
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def build_model(args, device: str, dtype: torch.dtype) -> TinyTransformer:
    config = TinyConfig(
        vocab_size=args.vocab_size,
        max_seq_len=args.max_seq_len,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        dtype=dtype,
    )
    model = TinyTransformer(config).to(device=device, dtype=dtype)
    model.eval()
    return model


@torch.no_grad()
def run_prefill(
    model: TinyTransformer,
    input_ids: torch.Tensor,
):
    return model.forward_prefill_with_kv_cache(input_ids)


@torch.no_grad()
def run_decode_loop(
    model: TinyTransformer,
    next_input_ids: torch.Tensor,
    kv_cache,
    start_pos: int,
    max_new_tokens: int,
):
    """
    纯 decode loop：
    从 next_input_ids 开始，循环生成 max_new_tokens 个 token。
    """
    cur_input_ids = next_input_ids
    cur_cache = kv_cache
    cur_start_pos = start_pos

    logits = None

    for _ in range(max_new_tokens):
        logits, cur_cache = model.forward_decode_with_kv_cache(
            input_ids=cur_input_ids,
            kv_cache=cur_cache,
            start_pos=cur_start_pos,
        )
        cur_input_ids = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        cur_start_pos += 1

    return logits, cur_cache


@torch.no_grad()
def benchmark_stage_breakdown_once(
    model: TinyTransformer,
    batch_size: int,
    seq_len: int,
    max_new_tokens: int,
    vocab_size: int,
    device: str,
):
    """
    单次测量:
    - prefill_ms
    - decode_ms
    - total_ms
    """
    input_ids = torch.randint(
        low=0,
        high=vocab_size,
        size=(batch_size, seq_len),
        device=device,
        dtype=torch.long,
    )

    # total start
    sync_if_needed(device)
    total_start = time.perf_counter()

    # prefill
    sync_if_needed(device)
    prefill_start = time.perf_counter()
    logits, kv_cache = run_prefill(model, input_ids)
    sync_if_needed(device)
    prefill_end = time.perf_counter()

    next_input_ids = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
    start_pos = seq_len

    # decode
    sync_if_needed(device)
    decode_start = time.perf_counter()
    _logits, _cache = run_decode_loop(
        model=model,
        next_input_ids=next_input_ids,
        kv_cache=kv_cache,
        start_pos=start_pos,
        max_new_tokens=max_new_tokens,
    )
    sync_if_needed(device)
    decode_end = time.perf_counter()

    # total end
    sync_if_needed(device)
    total_end = time.perf_counter()

    prefill_ms = (prefill_end - prefill_start) * 1000.0
    decode_ms = (decode_end - decode_start) * 1000.0
    total_ms = (total_end - total_start) * 1000.0

    return prefill_ms, decode_ms, total_ms


@torch.no_grad()
def benchmark_stage_breakdown_avg(
    model: TinyTransformer,
    batch_size: int,
    seq_len: int,
    max_new_tokens: int,
    vocab_size: int,
    device: str,
    warmup: int,
    repeat: int,
):
    # warmup
    for _ in range(warmup):
        _ = benchmark_stage_breakdown_once(
            model=model,
            batch_size=batch_size,
            seq_len=seq_len,
            max_new_tokens=max_new_tokens,
            vocab_size=vocab_size,
            device=device,
        )

    prefill_list = []
    decode_list = []
    total_list = []

    for _ in range(repeat):
        prefill_ms, decode_ms, total_ms = benchmark_stage_breakdown_once(
            model=model,
            batch_size=batch_size,
            seq_len=seq_len,
            max_new_tokens=max_new_tokens,
            vocab_size=vocab_size,
            device=device,
        )
        prefill_list.append(prefill_ms)
        decode_list.append(decode_ms)
        total_list.append(total_ms)

    avg_prefill_ms = sum(prefill_list) / len(prefill_list)
    avg_decode_ms = sum(decode_list) / len(decode_list)
    avg_total_ms = sum(total_list) / len(total_list)

    return avg_prefill_ms, avg_decode_ms, avg_total_ms


def safe_speedup(baseline: float, optimized: float) -> float:
    if optimized == 0:
        return float("inf")
    return baseline / optimized


def main():
    args = parse_args()

    output_dir = os.path.dirname(args.output_csv)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    device = args.device
    dtype = get_dtype(args.dtype)

    if device.startswith("cuda"):
        assert torch.cuda.is_available(), "CUDA is not available"

    torch.manual_seed(42)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(42)

    print("[INFO] Building eager model...")
    model_eager = build_model(args, device=device, dtype=dtype)

    print("[INFO] Building compile model...")
    model_compile = deepcopy(model_eager)
    model_compile = torch.compile(model_compile, mode=args.compile_mode)
    model_compile.eval()

    rows = []

    for batch_size in args.batch_sizes:
        for seq_len in args.seq_lens:
            required_max_seq_len = seq_len + args.max_new_tokens
            if required_max_seq_len > args.max_seq_len:
                print(
                    f"[WARN] Skipping batch_size={batch_size}, seq_len={seq_len} "
                    f"because seq_len + max_new_tokens = {required_max_seq_len} "
                    f"exceeds max_seq_len={args.max_seq_len}."
                )
                continue

            print(
                f"[INFO] Running batch_size={batch_size}, seq_len={seq_len}, "
                f"max_new_tokens={args.max_new_tokens} ..."
            )

            eager_prefill_ms, eager_decode_ms, eager_total_ms = benchmark_stage_breakdown_avg(
                model=model_eager,
                batch_size=batch_size,
                seq_len=seq_len,
                max_new_tokens=args.max_new_tokens,
                vocab_size=args.vocab_size,
                device=device,
                warmup=args.warmup,
                repeat=args.repeat,
            )

            compile_prefill_ms, compile_decode_ms, compile_total_ms = benchmark_stage_breakdown_avg(
                model=model_compile,
                batch_size=batch_size,
                seq_len=seq_len,
                max_new_tokens=args.max_new_tokens,
                vocab_size=args.vocab_size,
                device=device,
                warmup=args.warmup,
                repeat=args.repeat,
            )

            row = {
                "batch_size": batch_size,
                "seq_len": seq_len,
                "max_new_tokens": args.max_new_tokens,
                "eager_prefill_ms": eager_prefill_ms,
                "eager_decode_ms": eager_decode_ms,
                "eager_total_ms": eager_total_ms,
                "compile_prefill_ms": compile_prefill_ms,
                "compile_decode_ms": compile_decode_ms,
                "compile_total_ms": compile_total_ms,
                "speedup_prefill_compile_vs_eager": safe_speedup(eager_prefill_ms, compile_prefill_ms),
                "speedup_decode_compile_vs_eager": safe_speedup(eager_decode_ms, compile_decode_ms),
                "speedup_total_compile_vs_eager": safe_speedup(eager_total_ms, compile_total_ms),
            }
            rows.append(row)

            print(
                f"[RESULT] bs={batch_size}, seq={seq_len}, new_tokens={args.max_new_tokens} | "
                f"prefill eager={eager_prefill_ms:.4f} ms, compile={compile_prefill_ms:.4f} ms, "
                f"speedup={row['speedup_prefill_compile_vs_eager']:.4f}x | "
                f"decode eager={eager_decode_ms:.4f} ms, compile={compile_decode_ms:.4f} ms, "
                f"speedup={row['speedup_decode_compile_vs_eager']:.4f}x | "
                f"total eager={eager_total_ms:.4f} ms, compile={compile_total_ms:.4f} ms, "
                f"speedup={row['speedup_total_compile_vs_eager']:.4f}x"
            )

    fieldnames = [
        "batch_size",
        "seq_len",
        "max_new_tokens",
        "eager_prefill_ms",
        "eager_decode_ms",
        "eager_total_ms",
        "compile_prefill_ms",
        "compile_decode_ms",
        "compile_total_ms",
        "speedup_prefill_compile_vs_eager",
        "speedup_decode_compile_vs_eager",
        "speedup_total_compile_vs_eager",
    ]

    with open(args.output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"[DONE] Results saved to: {args.output_csv}")


if __name__ == "__main__":
    main()
