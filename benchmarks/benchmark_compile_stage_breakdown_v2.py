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

from models.tiny_transformer_v2 import TinyConfig, TinyTransformerV2


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark V2 TinyTransformer stage breakdown: eager vs torch.compile"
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


def build_model(args, device: str, dtype: torch.dtype):
    config = TinyConfig(
        vocab_size=args.vocab_size,
        max_seq_len=args.max_seq_len,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        dtype=dtype,
    )
    model = TinyTransformerV2(config).to(device=device, dtype=dtype)
    model.eval()
    return model


def allocate_kv_cache(
    batch_size: int,
    max_seq_len: int,
    num_layers: int,
    num_heads: int,
    hidden_size: int,
    device: str,
    dtype: torch.dtype,
):
    """
    预分配 V2 KV cache。

    假设每层 cache 结构为:
      (k_cache, v_cache)
    其中 shape:
      [batch_size, num_heads, max_seq_len, head_dim]
    """
    head_dim = hidden_size // num_heads
    kv_cache = []

    for _ in range(num_layers):
        k_cache = torch.zeros(
            (batch_size, num_heads, max_seq_len, head_dim),
            device=device,
            dtype=dtype,
        )
        v_cache = torch.zeros(
            (batch_size, num_heads, max_seq_len, head_dim),
            device=device,
            dtype=dtype,
        )
        kv_cache.append((k_cache, v_cache))

    return kv_cache


@torch.no_grad()
def run_prefill_v2(model, input_ids: torch.Tensor, kv_cache):
    """
    假设 V2 prefill 接口为:
        logits = model.forward_prefill(input_ids, kv_cache)
    或者:
        logits, kv_cache = model.forward_prefill(input_ids, kv_cache)

    这里兼容两种返回形式。
    """
    out = model.forward_prefill(input_ids=input_ids, kv_cache=kv_cache)

    if isinstance(out, tuple) and len(out) == 2:
        logits, kv_cache = out
    else:
        logits = out

    return logits, kv_cache


@torch.no_grad()
def run_decode_loop_v2(
    model,
    next_input_ids: torch.Tensor,
    kv_cache,
    start_pos: int,
    max_new_tokens: int,
):
    """
    V2 decode loop:
    假设接口为:
        logits = model.forward_decode(input_ids, kv_cache, start_pos)
    或者:
        logits, kv_cache = model.forward_decode(input_ids, kv_cache, start_pos)

    由于 V2 常见是原地写 cache，所以这里也兼容两种返回形式。
    """
    cur_input_ids = next_input_ids
    cur_start_pos = start_pos
    logits = None

    for _ in range(max_new_tokens):
        out = model.forward_decode(
            input_ids=cur_input_ids,
            kv_cache=kv_cache,
            start_pos=cur_start_pos,
        )

        if isinstance(out, tuple) and len(out) == 2:
            logits, kv_cache = out
        else:
            logits = out

        cur_input_ids = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        cur_start_pos += 1

    return logits, kv_cache


@torch.no_grad()
def benchmark_stage_breakdown_once(
    model,
    batch_size: int,
    seq_len: int,
    max_new_tokens: int,
    vocab_size: int,
    max_seq_len: int,
    num_layers: int,
    num_heads: int,
    hidden_size: int,
    device: str,
    dtype: torch.dtype,
):
    input_ids = torch.randint(
        low=0,
        high=vocab_size,
        size=(batch_size, seq_len),
        device=device,
        dtype=torch.long,
    )

    kv_cache = allocate_kv_cache(
        batch_size=batch_size,
        max_seq_len=max_seq_len,
        num_layers=num_layers,
        num_heads=num_heads,
        hidden_size=hidden_size,
        device=device,
        dtype=dtype,
    )

    sync_if_needed(device)
    total_start = time.perf_counter()

    # prefill
    sync_if_needed(device)
    prefill_start = time.perf_counter()
    logits, kv_cache = run_prefill_v2(model, input_ids, kv_cache)
    sync_if_needed(device)
    prefill_end = time.perf_counter()

    next_input_ids = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
    start_pos = seq_len

    # decode
    sync_if_needed(device)
    decode_start = time.perf_counter()
    _logits, _kv_cache = run_decode_loop_v2(
        model=model,
        next_input_ids=next_input_ids,
        kv_cache=kv_cache,
        start_pos=start_pos,
        max_new_tokens=max_new_tokens,
    )
    sync_if_needed(device)
    decode_end = time.perf_counter()

    sync_if_needed(device)
    total_end = time.perf_counter()

    prefill_ms = (prefill_end - prefill_start) * 1000.0
    decode_ms = (decode_end - decode_start) * 1000.0
    total_ms = (total_end - total_start) * 1000.0

    return prefill_ms, decode_ms, total_ms


@torch.no_grad()
def benchmark_stage_breakdown_avg(
    model,
    batch_size: int,
    seq_len: int,
    max_new_tokens: int,
    vocab_size: int,
    max_seq_len: int,
    num_layers: int,
    num_heads: int,
    hidden_size: int,
    device: str,
    dtype: torch.dtype,
    warmup: int,
    repeat: int,
):
    for _ in range(warmup):
        _ = benchmark_stage_breakdown_once(
            model=model,
            batch_size=batch_size,
            seq_len=seq_len,
            max_new_tokens=max_new_tokens,
            vocab_size=vocab_size,
            max_seq_len=max_seq_len,
            num_layers=num_layers,
            num_heads=num_heads,
            hidden_size=hidden_size,
            device=device,
            dtype=dtype,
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
            max_seq_len=max_seq_len,
            num_layers=num_layers,
            num_heads=num_heads,
            hidden_size=hidden_size,
            device=device,
            dtype=dtype,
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

    print("[INFO] Building eager V2 model...")
    model_eager = build_model(args, device=device, dtype=dtype)

    print("[INFO] Building compile V2 model...")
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
                f"[INFO] Running V2 batch_size={batch_size}, seq_len={seq_len}, "
                f"max_new_tokens={args.max_new_tokens} ..."
            )

            eager_prefill_ms, eager_decode_ms, eager_total_ms = benchmark_stage_breakdown_avg(
                model=model_eager,
                batch_size=batch_size,
                seq_len=seq_len,
                max_new_tokens=args.max_new_tokens,
                vocab_size=args.vocab_size,
                max_seq_len=args.max_seq_len,
                num_layers=args.num_layers,
                num_heads=args.num_heads,
                hidden_size=args.hidden_size,
                device=device,
                dtype=dtype,
                warmup=args.warmup,
                repeat=args.repeat,
            )

            compile_prefill_ms, compile_decode_ms, compile_total_ms = benchmark_stage_breakdown_avg(
                model=model_compile,
                batch_size=batch_size,
                seq_len=seq_len,
                max_new_tokens=args.max_new_tokens,
                vocab_size=args.vocab_size,
                max_seq_len=args.max_seq_len,
                num_layers=args.num_layers,
                num_heads=args.num_heads,
                hidden_size=args.hidden_size,
                device=device,
                dtype=dtype,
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
