import argparse
import csv
import math
import os
import time
from dataclasses import dataclass
from typing import Callable, Dict, List

import torch
import torch.nn.functional as F


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# Config
# ============================================================

@dataclass
class AttentionBenchmarkConfig:
    batch_size: int
    num_heads: int
    head_dim: int
    seq_len: int
    decode_steps: int = 64
    dtype: torch.dtype = torch.float16
    causal: bool = True
    warmup: int = 5
    iters: int = 20
    use_compile: bool = False


# ============================================================
# Utilities
# ============================================================

def synchronize():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def now_ms() -> float:
    return time.perf_counter() * 1000.0


def dtype_num_bytes(dtype: torch.dtype) -> int:
    if dtype == torch.float32:
        return 4
    if dtype == torch.float16:
        return 2
    if dtype == torch.bfloat16:
        return 2
    if dtype == torch.int8:
        return 1
    return 4


def parse_dtype(dtype_str: str) -> torch.dtype:
    dtype_str = dtype_str.lower()
    if dtype_str in ["fp16", "float16", "half"]:
        return torch.float16
    if dtype_str in ["bf16", "bfloat16"]:
        return torch.bfloat16
    if dtype_str in ["fp32", "float32"]:
        return torch.float32
    raise ValueError(f"Unsupported dtype: {dtype_str}")


def dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).replace("torch.", "")


def bytes_to_mb(nbytes: int) -> float:
    return nbytes / (1024 ** 2)


def tensor_nbytes(shape: List[int], dtype: torch.dtype) -> int:
    numel = 1
    for x in shape:
        numel *= x
    return numel * dtype_num_bytes(dtype)


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def print_result_table(results: List[Dict]):
    if not results:
        return

    headers = list(results[0].keys())
    widths = {h: max(len(h), max(len(str(r.get(h, ""))) for r in results)) for h in headers}

    def fmt(row):
        return " | ".join(str(row.get(h, "")).ljust(widths[h]) for h in headers)

    print(fmt({h: h for h in headers}))
    print("-+-".join("-" * widths[h] for h in headers))
    for r in results:
        print(fmt(r))


def save_csv(path: str, rows: List[Dict]):
    if not rows:
        return
    ensure_dir(os.path.dirname(path) or ".")
    headers = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def markdown_table(rows: List[Dict]) -> str:
    if not rows:
        return ""

    headers = list(rows[0].keys())
    lines = []
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")

    for r in rows:
        lines.append("| " + " | ".join(str(r.get(h, "")) for h in headers) + " |")

    return "\n".join(lines)


def save_markdown(path: str, sections: Dict[str, List[Dict]]):
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Attention Benchmark Raw Results")
        for section_name, rows in sections.items():
            f.write(f"## {section_name}\n")
            if rows:
                f.write(markdown_table(rows))
                f.write("\n")
            else:
                f.write("_No results_\n")


# ============================================================
# Key builders for summary
# ============================================================

def make_decode_key(row: Dict):
    return (
        row["impl"],
        row["bs"],
        row["heads"],
        row["hdim"],
        row["seq"],
        row["decode_steps"],
        row["dtype"],
    )


def make_config_key_without_impl_prefill(row: Dict):
    return (
        row["bs"],
        row["heads"],
        row["hdim"],
        row["seq"],
        row["dtype"],
    )


def make_config_key_without_impl_decode(row: Dict):
    return (
        row["bs"],
        row["heads"],
        row["hdim"],
        row["seq"],
        row["decode_steps"],
        row["dtype"],
    )


def safe_speedup(baseline: float, optimized: float):
    if optimized == 0:
        return None
    return round(baseline / optimized, 4)


def safe_improvement_pct(baseline: float, optimized: float):
    if baseline == 0:
        return None
    return round((baseline - optimized) / baseline * 100.0, 2)


# ============================================================
# Theoretical Memory Analysis
# ============================================================

def theoretical_prefill_memory(cfg: AttentionBenchmarkConfig) -> Dict[str, float]:
    B, H, T, D = cfg.batch_size, cfg.num_heads, cfg.seq_len, cfg.head_dim
    dtype = cfg.dtype

    q_bytes = tensor_nbytes([B, H, T, D], dtype)
    k_bytes = tensor_nbytes([B, H, T, D], dtype)
    v_bytes = tensor_nbytes([B, H, T, D], dtype)

    score_bytes = tensor_nbytes([B, H, T, T], dtype)
    prob_bytes = tensor_nbytes([B, H, T, T], dtype)
    out_bytes = tensor_nbytes([B, H, T, D], dtype)

    kv_cache_bytes = k_bytes + v_bytes

    return {
        "qkv_mb": round(bytes_to_mb(q_bytes + k_bytes + v_bytes), 3),
        "score_mb": round(bytes_to_mb(score_bytes), 3),
        "prob_mb": round(bytes_to_mb(prob_bytes), 3),
        "out_mb": round(bytes_to_mb(out_bytes), 3),
        "kv_cache_mb": round(bytes_to_mb(kv_cache_bytes), 3),
    }


def theoretical_decode_memory(cfg: AttentionBenchmarkConfig) -> Dict[str, float]:
    B, H, T0, D = cfg.batch_size, cfg.num_heads, cfg.seq_len, cfg.head_dim
    S = cfg.decode_steps
    dtype = cfg.dtype

    final_t = T0 + S

    final_k_cache_bytes = tensor_nbytes([B, H, final_t, D], dtype)
    final_v_cache_bytes = tensor_nbytes([B, H, final_t, D], dtype)
    final_score_step_bytes = tensor_nbytes([B, H, 1, final_t], dtype)
    final_out_step_bytes = tensor_nbytes([B, H, 1, D], dtype)

    return {
        "final_kv_cache_mb": round(bytes_to_mb(final_k_cache_bytes + final_v_cache_bytes), 3),
        "final_score_step_mb": round(bytes_to_mb(final_score_step_bytes), 6),
        "final_out_step_mb": round(bytes_to_mb(final_out_step_bytes), 6),
    }


# ============================================================
# Attention Implementations
# ============================================================

def manual_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool = True):
    d = q.size(-1)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d)

    if causal:
        tq, tk = q.size(-2), k.size(-2)
        if tq == tk:
            mask = torch.triu(
                torch.ones(tq, tk, device=q.device, dtype=torch.bool),
                diagonal=1
            )
            scores = scores.masked_fill(mask, float("-inf"))
        elif tq == 1:
            pass
        else:
            raise ValueError(f"Unsupported causal case: tq={tq}, tk={tk}")

    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, v)
    return out


def sdpa_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool = True):
    use_causal = causal and (q.size(-2) == k.size(-2))
    return F.scaled_dot_product_attention(
        q, k, v,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=use_causal,
    )


def maybe_compile(fn: Callable, use_compile: bool) -> Callable:
    if not use_compile:
        return fn
    if not hasattr(torch, "compile"):
        print("[WARN] torch.compile not available, fallback to eager.")
        return fn
    return torch.compile(fn)


# ============================================================
# Prefill
# ============================================================

def run_prefill_once(attn_fn: Callable, cfg: AttentionBenchmarkConfig):
    B, H, T, D = cfg.batch_size, cfg.num_heads, cfg.seq_len, cfg.head_dim
    dtype = cfg.dtype

    q = torch.randn(B, H, T, D, device=DEVICE, dtype=dtype)
    k = torch.randn(B, H, T, D, device=DEVICE, dtype=dtype)
    v = torch.randn(B, H, T, D, device=DEVICE, dtype=dtype)

    return attn_fn(q, k, v, causal=cfg.causal)


def benchmark_prefill(attn_fn: Callable, cfg: AttentionBenchmarkConfig) -> Dict:
    for _ in range(cfg.warmup):
        _ = run_prefill_once(attn_fn, cfg)
    synchronize()

    start = now_ms()
    for _ in range(cfg.iters):
        _ = run_prefill_once(attn_fn, cfg)
    synchronize()
    end = now_ms()

    theory = theoretical_prefill_memory(cfg)
    return {
        "prefill_ms": round((end - start) / cfg.iters, 3),
        **theory,
    }


# ============================================================
# Decode: dynamic cat
# ============================================================

def run_decode_dynamic_once(attn_fn: Callable, cfg: AttentionBenchmarkConfig):
    B, H, T0, D = cfg.batch_size, cfg.num_heads, cfg.seq_len, cfg.head_dim
    S = cfg.decode_steps
    dtype = cfg.dtype

    k_cache = torch.randn(B, H, T0, D, device=DEVICE, dtype=dtype)
    v_cache = torch.randn(B, H, T0, D, device=DEVICE, dtype=dtype)

    last_out = None
    for _ in range(S):
        q = torch.randn(B, H, 1, D, device=DEVICE, dtype=dtype)
        k_new = torch.randn(B, H, 1, D, device=DEVICE, dtype=dtype)
        v_new = torch.randn(B, H, 1, D, device=DEVICE, dtype=dtype)

        k_all = torch.cat([k_cache, k_new], dim=-2)
        v_all = torch.cat([v_cache, v_new], dim=-2)

        last_out = attn_fn(q, k_all, v_all, causal=cfg.causal)

        k_cache = k_all
        v_cache = v_all

    return last_out


def benchmark_decode_dynamic(attn_fn: Callable, cfg: AttentionBenchmarkConfig) -> Dict:
    for _ in range(cfg.warmup):
        _ = run_decode_dynamic_once(attn_fn, cfg)
    synchronize()

    start = now_ms()
    for _ in range(cfg.iters):
        _ = run_decode_dynamic_once(attn_fn, cfg)
    synchronize()
    end = now_ms()

    theory = theoretical_decode_memory(cfg)
    return {
        "decode_dynamic_ms": round((end - start) / cfg.iters, 3),
        **theory,
    }


# ============================================================
# Decode: preallocated cache
# ============================================================

def run_decode_preallocated_once(attn_fn: Callable, cfg: AttentionBenchmarkConfig):
    B, H, T0, D = cfg.batch_size, cfg.num_heads, cfg.seq_len, cfg.head_dim
    S = cfg.decode_steps
    dtype = cfg.dtype

    total_t = T0 + S
    k_cache = torch.empty(B, H, total_t, D, device=DEVICE, dtype=dtype)
    v_cache = torch.empty(B, H, total_t, D, device=DEVICE, dtype=dtype)

    k_cache[:, :, :T0, :] = torch.randn(B, H, T0, D, device=DEVICE, dtype=dtype)
    v_cache[:, :, :T0, :] = torch.randn(B, H, T0, D, device=DEVICE, dtype=dtype)

    last_out = None
    cur_len = T0

    for _ in range(S):
        q = torch.randn(B, H, 1, D, device=DEVICE, dtype=dtype)
        k_new = torch.randn(B, H, 1, D, device=DEVICE, dtype=dtype)
        v_new = torch.randn(B, H, 1, D, device=DEVICE, dtype=dtype)

        k_cache[:, :, cur_len:cur_len + 1, :] = k_new
        v_cache[:, :, cur_len:cur_len + 1, :] = v_new

        k_view = k_cache[:, :, :cur_len + 1, :]
        v_view = v_cache[:, :, :cur_len + 1, :]

        last_out = attn_fn(q, k_view, v_view, causal=cfg.causal)
        cur_len += 1

    return last_out


def benchmark_decode_preallocated(attn_fn: Callable, cfg: AttentionBenchmarkConfig) -> Dict:
    for _ in range(cfg.warmup):
        _ = run_decode_preallocated_once(attn_fn, cfg)
    synchronize()

    start = now_ms()
    for _ in range(cfg.iters):
        _ = run_decode_preallocated_once(attn_fn, cfg)
    synchronize()
    end = now_ms()

    theory = theoretical_decode_memory(cfg)
    return {
        "decode_prealloc_ms": round((end - start) / cfg.iters, 3),
        **theory,
    }


# ============================================================
# Driver
# ============================================================

def run_attention_experiment(configs: List[AttentionBenchmarkConfig]) -> Dict[str, List[Dict]]:
    prefill_results = []
    decode_dynamic_results = []
    decode_prealloc_results = []

    impls = {
        "manual": manual_attention,
        "sdpa": sdpa_attention,
    }

    for cfg in configs:
        for impl_name, impl_fn in impls.items():
            attn_fn = maybe_compile(impl_fn, cfg.use_compile)
            impl_tag = impl_name + ("+compile" if cfg.use_compile else "")

            prefill = benchmark_prefill(attn_fn, cfg)
            prefill_results.append({
                "impl": impl_tag,
                "bs": cfg.batch_size,
                "heads": cfg.num_heads,
                "hdim": cfg.head_dim,
                "seq": cfg.seq_len,
                "dtype": dtype_name(cfg.dtype),
                "prefill_ms": prefill["prefill_ms"],
                "qkv_mb": prefill["qkv_mb"],
                "score_mb": prefill["score_mb"],
                "prob_mb": prefill["prob_mb"],
                "out_mb": prefill["out_mb"],
                "kv_cache_mb": prefill["kv_cache_mb"],
            })

            decode_dyn = benchmark_decode_dynamic(attn_fn, cfg)
            decode_dynamic_results.append({
                "impl": impl_tag,
                "bs": cfg.batch_size,
                "heads": cfg.num_heads,
                "hdim": cfg.head_dim,
                "seq": cfg.seq_len,
                "decode_steps": cfg.decode_steps,
                "dtype": dtype_name(cfg.dtype),
                "decode_dynamic_ms": decode_dyn["decode_dynamic_ms"],
                "final_kv_cache_mb": decode_dyn["final_kv_cache_mb"],
                "final_score_step_mb": decode_dyn["final_score_step_mb"],
                "final_out_step_mb": decode_dyn["final_out_step_mb"],
            })

            decode_pre = benchmark_decode_preallocated(attn_fn, cfg)
            decode_prealloc_results.append({
                "impl": impl_tag,
                "bs": cfg.batch_size,
                "heads": cfg.num_heads,
                "hdim": cfg.head_dim,
                "seq": cfg.seq_len,
                "decode_steps": cfg.decode_steps,
                "dtype": dtype_name(cfg.dtype),
                "decode_prealloc_ms": decode_pre["decode_prealloc_ms"],
                "final_kv_cache_mb": decode_pre["final_kv_cache_mb"],
                "final_score_step_mb": decode_pre["final_score_step_mb"],
                "final_out_step_mb": decode_pre["final_out_step_mb"],
            })

    return {
        "prefill": prefill_results,
        "decode_dynamic": decode_dynamic_results,
        "decode_preallocated": decode_prealloc_results,
    }


def build_summary(results: Dict[str, List[Dict]]) -> List[Dict]:
    summary_rows = []

    prefill_rows = results["prefill"]
    decode_dyn_rows = results["decode_dynamic"]
    decode_pre_rows = results["decode_preallocated"]

    # 1) manual vs sdpa for prefill
    prefill_by_cfg = {}
    for row in prefill_rows:
        key = make_config_key_without_impl_prefill(row)
        prefill_by_cfg.setdefault(key, {})
        prefill_by_cfg[key][row["impl"]] = row

    for _, impl_map in prefill_by_cfg.items():
        if "manual" in impl_map and "sdpa" in impl_map:
            manual_row = impl_map["manual"]
            sdpa_row = impl_map["sdpa"]

            manual_t = manual_row["prefill_ms"]
            sdpa_t = sdpa_row["prefill_ms"]

            summary_rows.append({
                "category": "prefill_manual_vs_sdpa",
                "impl": "manual_vs_sdpa",
                "bs": manual_row["bs"],
                "heads": manual_row["heads"],
                "hdim": manual_row["hdim"],
                "seq": manual_row["seq"],
                "decode_steps": "",
                "dtype": manual_row["dtype"],
                "baseline_ms": manual_t,
                "optimized_ms": sdpa_t,
                "speedup": safe_speedup(manual_t, sdpa_t),
                "improvement_pct": safe_improvement_pct(manual_t, sdpa_t),
                "note": "speedup = manual / sdpa",
            })

    # 2) manual vs sdpa for decode_dynamic
    dyn_by_cfg = {}
    for row in decode_dyn_rows:
        key = make_config_key_without_impl_decode(row)
        dyn_by_cfg.setdefault(key, {})
        dyn_by_cfg[key][row["impl"]] = row

    for _, impl_map in dyn_by_cfg.items():
        if "manual" in impl_map and "sdpa" in impl_map:
            manual_row = impl_map["manual"]
            sdpa_row = impl_map["sdpa"]

            manual_t = manual_row["decode_dynamic_ms"]
            sdpa_t = sdpa_row["decode_dynamic_ms"]

            summary_rows.append({
                "category": "decode_dynamic_manual_vs_sdpa",
                "impl": "manual_vs_sdpa",
                "bs": manual_row["bs"],
                "heads": manual_row["heads"],
                "hdim": manual_row["hdim"],
                "seq": manual_row["seq"],
                "decode_steps": manual_row["decode_steps"],
                "dtype": manual_row["dtype"],
                "baseline_ms": manual_t,
                "optimized_ms": sdpa_t,
                "speedup": safe_speedup(manual_t, sdpa_t),
                "improvement_pct": safe_improvement_pct(manual_t, sdpa_t),
                "note": "speedup = manual / sdpa",
            })

    # 3) manual vs sdpa for decode_preallocated
    pre_by_cfg = {}
    for row in decode_pre_rows:
        key = make_config_key_without_impl_decode(row)
        pre_by_cfg.setdefault(key, {})
        pre_by_cfg[key][row["impl"]] = row

    for _, impl_map in pre_by_cfg.items():
        if "manual" in impl_map and "sdpa" in impl_map:
            manual_row = impl_map["manual"]
            sdpa_row = impl_map["sdpa"]

            manual_t = manual_row["decode_prealloc_ms"]
            sdpa_t = sdpa_row["decode_prealloc_ms"]

            summary_rows.append({
                "category": "decode_prealloc_manual_vs_sdpa",
                "impl": "manual_vs_sdpa",
                "bs": manual_row["bs"],
                "heads": manual_row["heads"],
                "hdim": manual_row["hdim"],
                "seq": manual_row["seq"],
                "decode_steps": manual_row["decode_steps"],
                "dtype": manual_row["dtype"],
                "baseline_ms": manual_t,
                "optimized_ms": sdpa_t,
                "speedup": safe_speedup(manual_t, sdpa_t),
                "improvement_pct": safe_improvement_pct(manual_t, sdpa_t),
                "note": "speedup = manual / sdpa",
            })

    # 4) dynamic vs preallocated for each impl
    dyn_lookup = {}
    for row in decode_dyn_rows:
        key = make_decode_key(row)
        dyn_lookup[key] = row

    pre_lookup = {}
    for row in decode_pre_rows:
        key = make_decode_key(row)
        pre_lookup[key] = row

    for key, dyn_row in dyn_lookup.items():
        if key in pre_lookup:
            pre_row = pre_lookup[key]

            dynamic_t = dyn_row["decode_dynamic_ms"]
            prealloc_t = pre_row["decode_prealloc_ms"]

            summary_rows.append({
                "category": "decode_dynamic_vs_prealloc",
                "impl": dyn_row["impl"],
                "bs": dyn_row["bs"],
                "heads": dyn_row["heads"],
                "hdim": dyn_row["hdim"],
                "seq": dyn_row["seq"],
                "decode_steps": dyn_row["decode_steps"],
                "dtype": dyn_row["dtype"],
                "baseline_ms": dynamic_t,
                "optimized_ms": prealloc_t,
                "speedup": safe_speedup(dynamic_t, prealloc_t),
                "improvement_pct": safe_improvement_pct(dynamic_t, prealloc_t),
                "note": "speedup = dynamic / prealloc",
            })

    return summary_rows


def export_results(results: Dict[str, List[Dict]], out_dir: str):
    ensure_dir(out_dir)

    summary_rows = build_summary(results)

    save_csv(os.path.join(out_dir, "prefill.csv"), results["prefill"])
    save_csv(os.path.join(out_dir, "decode_dynamic.csv"), results["decode_dynamic"])
    save_csv(os.path.join(out_dir, "decode_preallocated.csv"), results["decode_preallocated"])
    save_csv(os.path.join(out_dir, "summary.csv"), summary_rows)

    save_markdown(
        os.path.join(out_dir, "attention_results.md"),
        {
            "Prefill Results": results["prefill"],
            "Decode Dynamic Cat Results": results["decode_dynamic"],
            "Decode Preallocated Results": results["decode_preallocated"],
            "Summary": summary_rows,
        }
    )


# ============================================================
# CLI
# ============================================================

def parse_int_list(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def build_configs_from_args(args) -> List[AttentionBenchmarkConfig]:
    bs_list = parse_int_list(args.batch_sizes)
    seq_list = parse_int_list(args.seq_lens)
    dtype = parse_dtype(args.dtype)

    configs = []
    for bs in bs_list:
        for seq in seq_list:
            configs.append(
                AttentionBenchmarkConfig(
                    batch_size=bs,
                    num_heads=args.num_heads,
                    head_dim=args.head_dim,
                    seq_len=seq,
                    decode_steps=args.decode_steps,
                    dtype=dtype,
                    causal=not args.no_causal,
                    warmup=args.warmup,
                    iters=args.iters,
                    use_compile=args.use_compile,
                )
            )
    return configs


def build_argparser():
    parser = argparse.ArgumentParser(description="Attention benchmark for prefill/decode/manual/SDPA.")
    parser.add_argument("--batch-sizes", type=str, default="1,2", help="Comma-separated batch sizes, e.g. 1,2")
    parser.add_argument("--seq-lens", type=str, default="128,256,512", help="Comma-separated sequence lengths")
    parser.add_argument("--num-heads", type=int, default=8, help="Number of attention heads")
    parser.add_argument("--head-dim", type=int, default=64, help="Head dimension")
    parser.add_argument("--decode-steps", type=int, default=64, help="Number of decode steps")
    parser.add_argument("--dtype", type=str, default="fp16", help="fp16 | bf16 | fp32")
    parser.add_argument("--warmup", type=int, default=5, help="Warmup iterations")
    parser.add_argument("--iters", type=int, default=20, help="Measured iterations")
    parser.add_argument("--use-compile", action="store_true", help="Enable torch.compile")
    parser.add_argument("--no-causal", action="store_true", help="Disable causal attention")
    parser.add_argument("--out-dir", type=str, default="benchmarks/results/attention", help="Output directory")
    return parser


def main():
    parser = build_argparser()
    args = parser.parse_args()

    print(f"DEVICE={DEVICE}")
    print(f"ARGS={args}")

    configs = build_configs_from_args(args)
    print(f"Total configs: {len(configs)}")

    results = run_attention_experiment(configs)

    print("\n=== Prefill Results ===")
    print_result_table(results["prefill"])

    print("\n=== Decode Dynamic Cat Results ===")
    print_result_table(results["decode_dynamic"])

    print("\n=== Decode Preallocated Results ===")
    print_result_table(results["decode_preallocated"])

    summary_rows = build_summary(results)
    print("\n=== Summary ===")
    print_result_table(summary_rows)

    export_results(results, args.out_dir)
    print(f"\nResults exported to: {args.out_dir}")


if __name__ == "__main__":
    main()
