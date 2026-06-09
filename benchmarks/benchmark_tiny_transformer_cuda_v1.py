import argparse
import csv
import json
import math
import os
import platform
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


def run_cmd(cmd):
    try:
        return subprocess.check_output(
            cmd, shell=True, text=True, stderr=subprocess.STDOUT
        ).strip()
    except Exception as e:
        return f"ERROR: {e}"


def synchronize():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def safe_name(s):
    if s is None:
        return None
    return (
        str(s)
        .replace(" ", "_")
        .replace("/", "_")
        .replace("\\", "_")
        .replace(":", "_")
        .replace(";", "_")
        .replace(",", "_")
    )


def make_run_id(args):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    batch_str = "-".join(map(str, args.batch_sizes))
    seq_str = "-".join(map(str, args.seq_lens))

    run_id = (
        f"{timestamp}"
        f"_{args.dtype}"
        f"_bs{batch_str}"
        f"_seq{seq_str}"
        f"_nt{args.max_new_tokens}"
        f"_h{args.hidden_size}"
        f"_L{args.num_layers}"
        f"_H{args.num_heads}"
    )

    if args.run_name:
        run_id += f"_{safe_name(args.run_name)}"

    return run_id


def prepare_output_dirs(base_out_dir, run_id):
    base_out_dir = Path(base_out_dir)
    runs_root = base_out_dir / "runs"
    latest_root = base_out_dir / "latest"

    run_dir = runs_root / run_id

    run_dir.mkdir(parents=True, exist_ok=False)
    latest_root.mkdir(parents=True, exist_ok=True)

    return run_dir, latest_root


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def write_environment(output_path="environment.md"):
    output_path = Path(output_path)
    if output_path.parent:
        output_path.parent.mkdir(parents=True, exist_ok=True)

    lines = []
    lines.append("# Environment Report")
    lines.append(f"- Time: {datetime.now()}\n")
    lines.append(f"- Platform: {platform.platform()}\n")
    lines.append(f"- Python: {platform.python_version()}\n")
    lines.append(f"- PyTorch: {torch.__version__}\n")
    lines.append(f"- torch.version.cuda: {torch.version.cuda}\n")
    lines.append(f"- CUDA available: {torch.cuda.is_available()}\n")

    if torch.cuda.is_available():
        lines.append(f"- GPU count: {torch.cuda.device_count()}\n")
        lines.append(f"- GPU name: {torch.cuda.get_device_name(0)}\n")

        props = torch.cuda.get_device_properties(0)
        lines.append(f"- GPU total memory: {props.total_memory / 1024 ** 3:.2f} GB")
        lines.append(f"- Compute capability: {props.major}.{props.minor}\n")
        lines.append(f"- cuDNN available: {torch.backends.cudnn.is_available()}\n")
        lines.append(f"- cuDNN version: {torch.backends.cudnn.version()}\n")

        try:
            lines.append(f"- CUDA current device: {torch.cuda.current_device()}\n")
        except Exception as e:
            lines.append(f"- CUDA current device: ERROR: {e}\n")

    lines.append("\n## nvcc --version")
    lines.append("```text" + run_cmd("nvcc --version") + "\n```\n")

    lines.append("\n## nvidia-smi")
    lines.append("```text" + run_cmd("nvidia-smi") + "\n```\n")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


class TinySelfAttention(nn.Module):
    def __init__(self, hidden_size, num_heads):
        super().__init__()
        assert hidden_size % num_heads == 0

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads

        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.o_proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, x, use_causal_mask=True):
        # x: [B, T, C]
        B, T, C = x.shape

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        # scores: [B, H, T, T]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        if use_causal_mask:
            mask = torch.triu(
                torch.ones(T, T, device=x.device, dtype=torch.bool),
                diagonal=1,
            )
            scores = scores.masked_fill(mask, float("-inf"))

        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.o_proj(out)
        return out


class TinyDecoderBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, mlp_ratio=4):
        super().__init__()

        self.ln1 = nn.LayerNorm(hidden_size)
        self.attn = TinySelfAttention(hidden_size, num_heads)

        self.ln2 = nn.LayerNorm(hidden_size)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * mlp_ratio),
            nn.GELU(),
            nn.Linear(hidden_size * mlp_ratio, hidden_size),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x), use_causal_mask=True)
        x = x + self.mlp(self.ln2(x))
        return x


class TinyDecoderOnlyTransformer(nn.Module):
    def __init__(
        self,
        vocab_size=32000,
        max_seq_len=1024,
        hidden_size=512,
        num_layers=6,
        num_heads=8,
    ):
        super().__init__()

        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len

        self.token_emb = nn.Embedding(vocab_size, hidden_size)
        self.pos_emb = nn.Embedding(max_seq_len, hidden_size)

        self.blocks = nn.ModuleList(
            [
                TinyDecoderBlock(hidden_size, num_heads)
                for _ in range(num_layers)
            ]
        )

        self.ln_f = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids):
        # input_ids: [B, T]
        B, T = input_ids.shape

        if T > self.max_seq_len:
            raise ValueError(f"Input sequence length {T} exceeds max_seq_len {self.max_seq_len}")

        pos = torch.arange(0, T, device=input_ids.device).unsqueeze(0)
        x = self.token_emb(input_ids) + self.pos_emb(pos)

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        logits = self.lm_head(x)
        return logits


@torch.no_grad()
def greedy_decode_no_cache(model, input_ids, max_new_tokens):
    # Naive decode: every step recomputes the full sequence.
    generated = input_ids

    for _ in range(max_new_tokens):
        logits = model(generated)
        next_token_logits = logits[:, -1, :]
        next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
        generated = torch.cat([generated, next_token], dim=1)

    return generated


def benchmark_prefill(model, input_ids, warmup, repeat):
    for _ in range(warmup):
        _ = model(input_ids)
        synchronize()

    latencies = []

    for _ in range(repeat):
        synchronize()
        t0 = time.perf_counter()

        _ = model(input_ids)

        synchronize()
        t1 = time.perf_counter()

        latencies.append(t1 - t0)

    return sum(latencies) / len(latencies)


def benchmark_decode_no_cache(model, input_ids, max_new_tokens, warmup, repeat):
    for _ in range(warmup):
        _ = greedy_decode_no_cache(model, input_ids, max_new_tokens)
        synchronize()

    latencies = []
    peak_allocated = []
    peak_reserved = []

    for _ in range(repeat):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        synchronize()
        t0 = time.perf_counter()

        output = greedy_decode_no_cache(model, input_ids, max_new_tokens)

        synchronize()
        t1 = time.perf_counter()

        latency = t1 - t0
        latencies.append(latency)

        if torch.cuda.is_available():
            peak_allocated.append(torch.cuda.max_memory_allocated() / 1024 / 1024)
            peak_reserved.append(torch.cuda.max_memory_reserved() / 1024 / 1024)
        else:
            peak_allocated.append(0.0)
            peak_reserved.append(0.0)

    avg_latency = sum(latencies) / len(latencies)

    total_generated_tokens = input_ids.shape[0] * max_new_tokens
    tokens_per_s = total_generated_tokens / avg_latency if avg_latency > 0 else 0.0
    tpot = avg_latency / total_generated_tokens if total_generated_tokens > 0 else 0.0

    return {
        "decode_latency_s": avg_latency,
        "tokens_per_s": tokens_per_s,
        "tpot_s_per_token": tpot,
        "peak_mem_allocated_mb": sum(peak_allocated) / len(peak_allocated),
        "peak_mem_reserved_mb": sum(peak_reserved) / len(peak_reserved),
        "output_shape": str(list(output.shape)),
    }


def write_csv(results, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if not results:
        return

    fieldnames = list(results[0].keys())

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)


def write_markdown_report(results, path, config=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    lines = []
    lines.append("# C1 Offline Tiny Transformer CUDA Baseline Report")
    lines.append(f"- Time: {datetime.now()}\n")
    lines.append("- Model: randomly initialized decoder-only tiny transformer")
    lines.append("- Backend: PyTorch CUDA")
    lines.append("- Note: This benchmark does not require internet or Hugging Face model download.\n")

    if config is not None:
        lines.append("\n## Run Metadata")
        lines.append(f"- Run ID: `{config.get('run_id', 'N/A')}`\n")
        lines.append(f"- Run name: `{config.get('run_name', None)}`\n")
        lines.append(f"- Timestamp: `{config.get('timestamp', 'N/A')}`\n")

        lines.append("\n## Run Config")
        lines.append("```json")
        lines.append(json.dumps(config, indent=2, ensure_ascii=False))
        lines.append("```\n")

    lines.append("\n## Metrics")
    lines.append("- `prefill_ms`: latency of one forward pass over the input prompt.\n")
    lines.append("- `decode_latency_s`: total latency to generate `max_new_tokens` with naive no-cache decoding.\n")
    lines.append("- `tokens/s`: aggregate generated tokens per second.\n")
    lines.append("- `TPOT_ms`: time per output token in milliseconds.\n")
    lines.append("- `peak_alloc_MB`: PyTorch peak allocated GPU memory.\n")
    lines.append("- `peak_reserved_MB`: PyTorch peak reserved GPU memory.\n")

    lines.append("\n## Results")
    headers = [
        "dtype",
        "batch",
        "seq_len",
        "new_tokens",
        "prefill_ms",
        "decode_latency_s",
        "tokens/s",
        "TPOT_ms",
        "peak_alloc_MB",
        "peak_reserved_MB",
    ]

    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")

    for r in results:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(r["dtype"]),
                    str(r["batch_size"]),
                    str(r["seq_len"]),
                    str(r["max_new_tokens"]),
                    f"{r['prefill_latency_s'] * 1000:.2f}",
                    f"{r['decode_latency_s']:.4f}",
                    f"{r['tokens_per_s']:.2f}",
                    f"{r['tpot_s_per_token'] * 1000:.2f}",
                    f"{r['peak_mem_allocated_mb']:.1f}",
                    f"{r['peak_mem_reserved_mb']:.1f}",
                ]
            )
            + " |"
        )

    lines.append("\n## Initial Analysis")
    lines.append("1. This benchmark establishes a no-cache autoregressive decoding baseline.\n")
    lines.append("2. In no-cache decoding, every generated token recomputes the full sequence, so decode latency is expected to increase with longer sequence length and output length.\n")
    lines.append("3. Larger batch sizes may improve aggregate tokens/s by increasing GPU utilization, but can also increase latency and memory usage.\n")
    lines.append("4. FP16 is expected to reduce memory usage and may improve throughput on Tensor Core capable GPUs.\n")
    lines.append("5. These results will be compared with KV-cache decoding in later phases.\n")

    lines.append("\n## Notes for Later Comparison")
    lines.append("- C2/C3 should implement KV-cache decode and compare TPOT against this no-cache baseline.\n")
    lines.append("- C6 can compare FP32/FP16/INT8 or other quantization modes.\n")
    lines.append("- C8 can evaluate batching and serving-level scheduling.\n")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def copy_file(src, dst):
    src = Path(src)
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)

    if src.exists():
        shutil.copy2(src, dst)


def print_result_locations(run_dir, latest_dir):
    print("\n================ Result Locations ================")
    print(f"Run directory:")
    print(f"  {run_dir}")
    print("")
    print("Run files:")
    print(f"  {run_dir / 'config.json'}")
    print(f"  {run_dir / 'environment.md'}")
    print(f"  {run_dir / 'tiny_transformer_cuda_baseline.csv'}")
    print(f"  {run_dir / 'benchmark_report.md'}")
    print("")
    print("Latest directory:")
    print(f"  {latest_dir}")
    print("")
    print("Latest summary:")
    print("  benchmarks/benchmark_report.md")
    print("==================================================\n")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--dtype", type=str, default="fp16", choices=["fp32", "fp16"])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--seq-lens", type=int, nargs="+", default=[32, 64, 128])
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=3)

    parser.add_argument("--vocab-size", type=int, default=32000)
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--hidden-size", type=int, default=384)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=6)

    parser.add_argument("--out-dir", type=str, default="benchmarks/results")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--seed", type=int, default=0)

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    run_id = make_run_id(args)
    run_dir, latest_dir = prepare_output_dirs(args.out_dir, run_id)

    config = vars(args).copy()
    config["run_id"] = run_id
    config["timestamp"] = datetime.now().isoformat()
    config["device"] = "cuda"

    save_json(config, run_dir / "config.json")

    # Save environment snapshot both in run-specific directory and latest directory.
    write_environment(run_dir / "environment.md")
    write_environment(latest_dir / "environment.md")

    # Optional root-level environment summary for quick access.
    write_environment("environment.md")

    device = "cuda"

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    dtype = torch.float16 if args.dtype == "fp16" else torch.float32

    print("Building TinyDecoderOnlyTransformer")
    print(
        f"hidden={args.hidden_size}, layers={args.num_layers}, "
        f"heads={args.num_heads}, dtype={args.dtype}"
    )
    print(f"Run ID: {run_id}")
    print(f"Run dir: {run_dir}")

    model = TinyDecoderOnlyTransformer(
        vocab_size=args.vocab_size,
        max_seq_len=args.max_seq_len,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
    ).to(device=device, dtype=dtype)

    model.eval()

    results = []

    for batch_size in args.batch_sizes:
        for seq_len in args.seq_lens:
            if seq_len + args.max_new_tokens > args.max_seq_len:
                print(
                    f"Skip batch={batch_size}, seq_len={seq_len}: "
                    f"seq_len + max_new_tokens exceeds max_seq_len"
                )
                continue

            print(f"Benchmark batch={batch_size}, seq_len={seq_len}")

            input_ids = torch.randint(
                low=0,
                high=args.vocab_size,
                size=(batch_size, seq_len),
                device=device,
                dtype=torch.long,
            )

            try:
                prefill_latency = benchmark_prefill(
                    model=model,
                    input_ids=input_ids,
                    warmup=args.warmup,
                    repeat=args.repeat,
                )

                decode_result = benchmark_decode_no_cache(
                    model=model,
                    input_ids=input_ids,
                    max_new_tokens=args.max_new_tokens,
                    warmup=args.warmup,
                    repeat=args.repeat,
                )

                row = {
                    "run_id": run_id,
                    "dtype": args.dtype,
                    "batch_size": batch_size,
                    "seq_len": seq_len,
                    "max_new_tokens": args.max_new_tokens,
                    "hidden_size": args.hidden_size,
                    "num_layers": args.num_layers,
                    "num_heads": args.num_heads,
                    "vocab_size": args.vocab_size,
                    "prefill_latency_s": prefill_latency,
                    **decode_result,
                }

                print(row)
                results.append(row)

            except torch.cuda.OutOfMemoryError:
                print(f"OOM: batch={batch_size}, seq_len={seq_len}")
                torch.cuda.empty_cache()

    if results:
        run_csv_path = run_dir / "tiny_transformer_cuda_baseline.csv"
        run_md_path = run_dir / "benchmark_report.md"

        latest_csv_path = latest_dir / "tiny_transformer_cuda_baseline.csv"
        latest_md_path = latest_dir / "benchmark_report.md"
        latest_config_path = latest_dir / "config.json"

        root_latest_md_path = Path("benchmarks/benchmark_report.md")

        write_csv(results, run_csv_path)
        write_markdown_report(results, run_md_path, config=config)

        # Update latest snapshot.
        write_csv(results, latest_csv_path)
        write_markdown_report(results, latest_md_path, config=config)
        save_json(config, latest_config_path)

        # Update root-level convenient latest report.
        write_markdown_report(results, root_latest_md_path, config=config)

        print_result_locations(run_dir, latest_dir)

    else:
        print("No successful benchmark results.")
        print(f"Run directory with config/environment still exists: {run_dir}")


if __name__ == "__main__":
    main()
