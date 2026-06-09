import argparse
import csv
import os
import sys
import time
from copy import deepcopy

import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.tiny_transformer import TinyConfig, TinyTransformer

def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark V1 TinyTransformer single-step decode: eager vs torch.compile"
    )

    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--dtype",
        type=str,
        default="float16",
        choices=["float16", "bfloat16", "float32"],
    )

    parser.add_argument("--vocab_size", type=int, default=32000)
    parser.add_argument("--max_seq_len", type=int, default=512)
    parser.add_argument("--hidden_size", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--num_heads", type=int, default=4)

    parser.add_argument("--batch_sizes", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--seq_lens", type=int, nargs="+", default=[128, 256, 512])

    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=20)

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
def prepare_decode_state(
    model: TinyTransformer,
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    device: str,
):
    """
    先做一次 prefill，构造 single-step decode 所需的:
    - next_input_ids: [B, 1]
    - kv_cache
    - start_pos = seq_len
    """
    input_ids = torch.randint(
        low=0,
        high=vocab_size,
        size=(batch_size, seq_len),
        device=device,
        dtype=torch.long,
    )

    # V1 接口：prefill
    logits, kv_cache = model.forward_prefill_with_kv_cache(input_ids)

    # 取最后一个位置的 argmax 作为下一步输入
    next_input_ids = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)  # [B, 1]
    start_pos = seq_len

    return next_input_ids, kv_cache, start_pos


@torch.no_grad()
def benchmark_single_decode(
    model: TinyTransformer,
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    device: str,
    warmup: int,
    repeat: int,
) -> float:
    """
    测量单步 decode 的平均 latency（毫秒）
    """
    next_input_ids, kv_cache, start_pos = prepare_decode_state(
        model=model,
        batch_size=batch_size,
        seq_len=seq_len,
        vocab_size=vocab_size,
        device=device,
    )

    # warmup
    for _ in range(warmup):
        _logits, _new_cache = model.forward_decode_with_kv_cache(
            input_ids=next_input_ids,
            kv_cache=kv_cache,
            start_pos=start_pos,
        )
    sync_if_needed(device)

    # timed
    start_t = time.perf_counter()
    for _ in range(repeat):
        _logits, _new_cache = model.forward_decode_with_kv_cache(
            input_ids=next_input_ids,
            kv_cache=kv_cache,
            start_pos=start_pos,
        )
    sync_if_needed(device)
    end_t = time.perf_counter()

    avg_ms = (end_t - start_t) * 1000.0 / repeat
    return avg_ms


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
            if seq_len >= args.max_seq_len:
                print(
                    f"[WARN] Skipping batch_size={batch_size}, seq_len={seq_len} "
                    f"because decode start_pos={seq_len} requires max_seq_len > seq_len "
                    f"(current max_seq_len={args.max_seq_len})."
                )
                continue

            print(f"[INFO] Running batch_size={batch_size}, seq_len={seq_len} ...")

            eager_ms = benchmark_single_decode(
                model=model_eager,
                batch_size=batch_size,
                seq_len=seq_len,
                vocab_size=args.vocab_size,
                device=device,
                warmup=args.warmup,
                repeat=args.repeat,
            )

            compile_ms = benchmark_single_decode(
                model=model_compile,
                batch_size=batch_size,
                seq_len=seq_len,
                vocab_size=args.vocab_size,
                device=device,
                warmup=args.warmup,
                repeat=args.repeat,
            )

            speedup = eager_ms / compile_ms

            row = {
                "batch_size": batch_size,
                "seq_len": seq_len,
                "eager_single_decode_ms": eager_ms,
                "compile_single_decode_ms": compile_ms,
                "speedup_compile_vs_eager": speedup,
            }
            rows.append(row)

            print(
                f"[RESULT] bs={batch_size}, seq={seq_len}, "
                f"eager={eager_ms:.4f} ms, "
                f"compile={compile_ms:.4f} ms, "
                f"speedup={speedup:.4f}x"
            )

    fieldnames = [
        "batch_size",
        "seq_len",
        "eager_single_decode_ms",
        "compile_single_decode_ms",
        "speedup_compile_vs_eager",
    ]

    with open(args.output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"[DONE] Results saved to: {args.output_csv}")


if __name__ == "__main__":
    main()
