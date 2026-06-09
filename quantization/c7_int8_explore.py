import os
import json
import time
import glob
import argparse
import statistics
from pathlib import Path

import numpy as np
import onnxruntime as ort

try:
    from onnxruntime.quantization import quantize_dynamic, QuantType
except Exception as e:
    raise RuntimeError(
        "Failed to import onnxruntime.quantization. "
        "Please make sure onnxruntime or onnxruntime-gpu is installed correctly."
    ) from e


def find_default_fp32_model():
    candidates = []
    patterns = [
        "*fp32*last_logits*.onnx",
        "*fp32*.onnx",
        "*last_logits*.onnx",
        "*.onnx",
    ]
    for p in patterns:
        candidates.extend(glob.glob(p))
    candidates = sorted(set(candidates))

    # Prefer fp32 and last_logits
    preferred = []
    for c in candidates:
        name = os.path.basename(c).lower()
        if "int8" in name or "quant" in name:
            continue
        score = 0
        if "fp32" in name:
            score += 10
        if "last_logits" in name:
            score += 5
        if "fp16" in name:
            score -= 5
        preferred.append((score, c))

    if not preferred:
        return None

    preferred.sort(reverse=True)
    return preferred[0][1]


def make_session(model_path, providers=None, intra_op_num_threads=0, inter_op_num_threads=0):
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    if intra_op_num_threads and intra_op_num_threads > 0:
        so.intra_op_num_threads = intra_op_num_threads
    if inter_op_num_threads and inter_op_num_threads > 0:
        so.inter_op_num_threads = inter_op_num_threads

    if providers is None:
        providers = ["CPUExecutionProvider"]

    sess = ort.InferenceSession(model_path, sess_options=so, providers=providers)
    return sess


def input_type_to_np_dtype(type_str):
    s = str(type_str).lower()
    if "int64" in s:
        return np.int64
    if "int32" in s:
        return np.int32
    if "float16" in s:
        return np.float16
    if "float" in s:
        return np.float32
    if "bool" in s:
        return np.bool_
    return np.float32


def resolve_shape(shape, batch_size, seq_len):
    resolved = []
    for i, dim in enumerate(shape):
        if isinstance(dim, int) and dim > 0:
            resolved.append(dim)
        else:
            if i == 0:
                resolved.append(batch_size)
            elif i == 1:
                resolved.append(seq_len)
            else:
                resolved.append(1)
    return resolved


def make_inputs(sess, batch_size, seq_len, vocab_size, seed=0):
    rng = np.random.default_rng(seed)
    feeds = {}

    for inp in sess.get_inputs():
        name = inp.name
        dtype = input_type_to_np_dtype(inp.type)
        shape = resolve_shape(inp.shape, batch_size, seq_len)

        lname = name.lower()

        if "input_ids" in lname or "ids" in lname:
            if np.issubdtype(dtype, np.integer):
                feeds[name] = rng.integers(
                    low=0,
                    high=vocab_size,
                    size=shape,
                    dtype=dtype,
                )
            else:
                feeds[name] = rng.normal(0, 1, size=shape).astype(dtype)

        elif "attention_mask" in lname or "mask" in lname:
            if dtype == np.bool_:
                feeds[name] = np.ones(shape, dtype=np.bool_)
            elif np.issubdtype(dtype, np.integer):
                feeds[name] = np.ones(shape, dtype=dtype)
            else:
                feeds[name] = np.ones(shape, dtype=dtype)

        elif "token_type" in lname:
            if np.issubdtype(dtype, np.integer):
                feeds[name] = np.zeros(shape, dtype=dtype)
            else:
                feeds[name] = np.zeros(shape, dtype=dtype)

        else:
            if dtype == np.bool_:
                feeds[name] = np.ones(shape, dtype=np.bool_)
            elif np.issubdtype(dtype, np.integer):
                feeds[name] = rng.integers(
                    low=0,
                    high=vocab_size,
                    size=shape,
                    dtype=dtype,
                )
            else:
                feeds[name] = rng.normal(0, 1, size=shape).astype(dtype)

    return feeds


def percentile(values, q):
    arr = np.asarray(values, dtype=np.float64)
    return float(np.percentile(arr, q))


def benchmark(sess, batch_size, seq_len, vocab_size, warmup, repeat, seed_base=1000):
    # Warmup
    for i in range(warmup):
        feeds = make_inputs(sess, batch_size, seq_len, vocab_size, seed=seed_base + i)
        sess.run(None, feeds)

    times_ms = []
    for i in range(repeat):
        feeds = make_inputs(sess, batch_size, seq_len, vocab_size, seed=seed_base + 10000 + i)
        t0 = time.perf_counter()
        sess.run(None, feeds)
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)

    avg = statistics.mean(times_ms)
    std = statistics.pstdev(times_ms) if len(times_ms) > 1 else 0.0

    return {
        "avg_ms": float(avg),
        "p50_ms": percentile(times_ms, 50),
        "p90_ms": percentile(times_ms, 90),
        "p95_ms": percentile(times_ms, 95),
        "p99_ms": percentile(times_ms, 99),
        "min_ms": float(min(times_ms)),
        "max_ms": float(max(times_ms)),
        "std_ms": float(std),
        "repeat": repeat,
        "warmup": warmup,
        "samples_per_second": float(batch_size * 1000.0 / avg),
        "tokens_per_second": float(batch_size * seq_len * 1000.0 / avg),
    }


def cosine_similarity(a, b, eps=1e-12):
    a = a.reshape(-1).astype(np.float64)
    b = b.reshape(-1).astype(np.float64)
    denom = np.linalg.norm(a) * np.linalg.norm(b) + eps
    return float(np.dot(a, b) / denom)


def top1_agreement(a, b):
    a = np.asarray(a)
    b = np.asarray(b)

    if a.ndim == 0 or b.ndim == 0:
        return float(a == b)

    # If logits shape is [B, V] or [B, S, V], compare argmax over last dimension
    a_top = np.argmax(a, axis=-1)
    b_top = np.argmax(b, axis=-1)
    return float(np.mean(a_top == b_top))


def correctness_validation(fp32_sess, int8_sess, batch_size, seq_len, vocab_size, num_cases):
    records = []

    for i in range(num_cases):
        feeds = make_inputs(fp32_sess, batch_size, seq_len, vocab_size, seed=202600 + i)

        fp32_outs = fp32_sess.run(None, feeds)
        int8_outs = int8_sess.run(None, feeds)

        # Compare first output by default
        a = np.asarray(fp32_outs[0]).astype(np.float32)
        b = np.asarray(int8_outs[0]).astype(np.float32)

        diff = a - b
        abs_diff = np.abs(diff)

        rec = {
            "case": i,
            "output_shape": list(a.shape),
            "max_abs_diff": float(np.max(abs_diff)),
            "mean_abs_diff": float(np.mean(abs_diff)),
            "median_abs_diff": float(np.median(abs_diff)),
            "rmse": float(np.sqrt(np.mean(diff * diff))),
            "cosine_similarity": cosine_similarity(a, b),
            "top1_agreement": top1_agreement(a, b),
        }
        records.append(rec)

    summary = {
        "num_cases": num_cases,
        "max_abs_diff_max": float(max(r["max_abs_diff"] for r in records)),
        "max_abs_diff_mean": float(statistics.mean(r["max_abs_diff"] for r in records)),
        "mean_abs_diff_mean": float(statistics.mean(r["mean_abs_diff"] for r in records)),
        "rmse_mean": float(statistics.mean(r["rmse"] for r in records)),
        "cosine_similarity_mean": float(statistics.mean(r["cosine_similarity"] for r in records)),
        "top1_agreement_mean": float(statistics.mean(r["top1_agreement"] for r in records)),
        "per_case": records,
    }

    return summary


def file_size_mb(path):
    return os.path.getsize(path) / 1024.0 / 1024.0


def print_model_io(sess, title):
    print()
    print("=" * 80)
    print(title)
    print("=" * 80)
    print("Providers:", sess.get_providers())
    print()
    print("[Inputs]")
    for inp in sess.get_inputs():
        print(f"  name={inp.name}, type={inp.type}, shape={inp.shape}")
    print()
    print("[Outputs]")
    for out in sess.get_outputs():
        print(f"  name={out.name}, type={out.type}, shape={out.shape}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fp32_model", type=str, default=None)
    parser.add_argument("--int8_model", type=str, default="distilgpt2_forward_int8_dynamic.onnx")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--seq_len", type=int, default=64)
    parser.add_argument("--vocab_size", type=int, default=50257)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeat", type=int, default=100)
    parser.add_argument("--correctness_cases", type=int, default=10)
    parser.add_argument("--intra_op_num_threads", type=int, default=0)
    parser.add_argument("--inter_op_num_threads", type=int, default=0)
    parser.add_argument("--skip_quantize", action="store_true")
    args = parser.parse_args()

    fp32_model = args.fp32_model
    if fp32_model is None:
        fp32_model = find_default_fp32_model()

    if fp32_model is None or not os.path.exists(fp32_model):
        raise FileNotFoundError(
            "Could not find FP32 ONNX model automatically. "
            "Please pass --fp32_model your_fp32_model.onnx"
        )

    int8_model = args.int8_model

    print()
    print("=" * 80)
    print("C7 INT8 Deployment Exploration")
    print("=" * 80)
    print(f"FP32 model:  {fp32_model}")
    print(f"INT8 model:  {int8_model}")
    print(f"Batch size:  {args.batch_size}")
    print(f"Seq length:  {args.seq_len}")
    print(f"Vocab size:  {args.vocab_size}")
    print(f"Warmup:      {args.warmup}")
    print(f"Repeat:      {args.repeat}")
    print(f"Correctness cases: {args.correctness_cases}")
    print(f"Available ORT providers: {ort.get_available_providers()}")

    # 1. ORT dynamic quantization
    print()
    print("=" * 80)
    print("[1] ORT dynamic quantization")
    print("=" * 80)

    if args.skip_quantize and os.path.exists(int8_model):
        print(f"Skip quantization. Existing INT8 model found: {int8_model}")
    else:
        print("Running quantize_dynamic...")
        print("Note: dynamic quantization is mainly a CPU-oriented INT8 baseline.")
        quantize_dynamic(
            model_input=fp32_model,
            model_output=int8_model,
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["MatMul", "Gemm"],
            per_channel=False,
            reduce_range=False,
        )
        print(f"Saved INT8 dynamic model: {int8_model}")

    if not os.path.exists(int8_model):
        raise FileNotFoundError(f"INT8 model was not generated: {int8_model}")

    fp32_size = file_size_mb(fp32_model)
    int8_size = file_size_mb(int8_model)
    size_reduction = (fp32_size - int8_size) / fp32_size * 100.0 if fp32_size > 0 else 0.0

    print()
    print("[Model size]")
    print(f"FP32 model size: {fp32_size:.3f} MB")
    print(f"INT8 model size: {int8_size:.3f} MB")
    print(f"Size reduction:  {size_reduction:.1f}%")

    # Create CPU sessions
    fp32_sess = make_session(
        fp32_model,
        providers=["CPUExecutionProvider"],
        intra_op_num_threads=args.intra_op_num_threads,
        inter_op_num_threads=args.inter_op_num_threads,
    )
    int8_sess = make_session(
        int8_model,
        providers=["CPUExecutionProvider"],
        intra_op_num_threads=args.intra_op_num_threads,
        inter_op_num_threads=args.inter_op_num_threads,
    )

    print_model_io(fp32_sess, "[FP32 CPU session IO]")
    print_model_io(int8_sess, "[INT8 CPU session IO]")

    # 2. correctness validation
    print()
    print("=" * 80)
    print("[2] Correctness validation: ORT CPU FP32 vs ORT CPU INT8 dynamic")
    print("=" * 80)

    correctness = correctness_validation(
        fp32_sess,
        int8_sess,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        vocab_size=args.vocab_size,
        num_cases=args.correctness_cases,
    )

    print(f"num_cases:                {correctness['num_cases']}")
    print(f"max_abs_diff_max:         {correctness['max_abs_diff_max']:.6f}")
    print(f"max_abs_diff_mean:        {correctness['max_abs_diff_mean']:.6f}")
    print(f"mean_abs_diff_mean:       {correctness['mean_abs_diff_mean']:.6f}")
    print(f"rmse_mean:                {correctness['rmse_mean']:.6f}")
    print(f"cosine_similarity_mean:   {correctness['cosine_similarity_mean']:.8f}")
    print(f"top1_agreement_mean:      {correctness['top1_agreement_mean']:.6f}")

    # 3. CPU FP32 vs CPU INT8 benchmark
    print()
    print("=" * 80)
    print("[3] CPU benchmark: FP32 vs INT8 dynamic")
    print("=" * 80)

    print("Benchmarking FP32 CPU...")
    fp32_bench = benchmark(
        fp32_sess,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        vocab_size=args.vocab_size,
        warmup=args.warmup,
        repeat=args.repeat,
        seed_base=300000,
    )

    print("Benchmarking INT8 dynamic CPU...")
    int8_bench = benchmark(
        int8_sess,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        vocab_size=args.vocab_size,
        warmup=args.warmup,
        repeat=args.repeat,
        seed_base=400000,
    )

    speedup = fp32_bench["avg_ms"] / int8_bench["avg_ms"] if int8_bench["avg_ms"] > 0 else 0.0
    latency_reduction = (
        (fp32_bench["avg_ms"] - int8_bench["avg_ms"]) / fp32_bench["avg_ms"] * 100.0
        if fp32_bench["avg_ms"] > 0 else 0.0
    )

    print()
    print("[FP32 CPU benchmark]")
    print(
        "benchmark avg={avg_ms:.6f} ms p50={p50_ms:.6f} p90={p90_ms:.6f} "
        "p95={p95_ms:.6f} p99={p99_ms:.6f} min={min_ms:.6f} max={max_ms:.6f} std={std_ms:.6f}".format(
            **fp32_bench
        )
    )
    print(f"samples/s={fp32_bench['samples_per_second']:.3f}, tokens/s={fp32_bench['tokens_per_second']:.3f}")

    print()
    print("[INT8 dynamic CPU benchmark]")
    print(
        "benchmark avg={avg_ms:.6f} ms p50={p50_ms:.6f} p90={p90_ms:.6f} "
        "p95={p95_ms:.6f} p99={p99_ms:.6f} min={min_ms:.6f} max={max_ms:.6f} std={std_ms:.6f}".format(
            **int8_bench
        )
    )
    print(f"samples/s={int8_bench['samples_per_second']:.3f}, tokens/s={int8_bench['tokens_per_second']:.3f}")

    print()
    print("[CPU INT8 speedup calculation]")
    print(f"FP32 CPU avg latency:     {fp32_bench['avg_ms']:.6f} ms")
    print(f"INT8 CPU avg latency:     {int8_bench['avg_ms']:.6f} ms")
    print(f"Speedup:                  {speedup:.2f}x")
    print(f"Latency reduction:        {latency_reduction:.1f}%")

    # 4. TensorRT INT8 workflow note
    print()
    print("=" * 80)
    print("[4] TensorRT INT8 calibration workflow status")
    print("=" * 80)
    print("TensorRT INT8 is not force-run in this script.")
    print("Reason:")
    print("  TensorRT INT8 deployment requires a representative calibration dataset,")
    print("  calibration data reader, calibration cache generation, INT8 engine build,")
    print("  and additional accuracy validation.")
    print("This script records INT8 as an exploratory deployment path and provides")
    print("a stable ORT dynamic quantization CPU-oriented baseline.")

    results = {
        "task": "C7 INT8 Deployment Exploration",
        "fp32_model": fp32_model,
        "int8_model": int8_model,
        "batch_size": args.batch_size,
        "seq_len": args.seq_len,
        "vocab_size": args.vocab_size,
        "available_providers": ort.get_available_providers(),
        "model_size": {
            "fp32_mb": fp32_size,
            "int8_mb": int8_size,
            "size_reduction_percent": size_reduction,
        },
        "correctness": correctness,
        "benchmark": {
            "fp32_cpu": fp32_bench,
            "int8_dynamic_cpu": int8_bench,
            "speedup_int8_vs_fp32": speedup,
            "latency_reduction_percent": latency_reduction,
        },
        "tensorrt_int8_status": {
            "status": "not_force_run",
            "reason": (
                "TensorRT INT8 requires representative calibration data, "
                "calibration cache generation, INT8 engine build, and additional accuracy validation."
            ),
            "report_positioning": "exploratory_path",
        },
    }

    with open("c7_int8_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    with open("c7_int8_summary.txt", "w", encoding="utf-8") as f:
        f.write("C7 INT8 Deployment Exploration Summary")
        f.write("=" * 80 + "\n")
        f.write(f"FP32 model: {fp32_model}\n")
        f.write(f"INT8 model: {int8_model}\n")
        f.write(f"Batch size: {args.batch_size}\n")
        f.write(f"Sequence length: {args.seq_len}\n")
        f.write("\n")
        f.write("[Model size]\n")
        f.write(f"FP32 model size: {fp32_size:.3f} MB")
        f.write(f"INT8 model size: {int8_size:.3f} MB")
        f.write(f"Size reduction: {size_reduction:.1f}%\n")
        f.write("\n")
        f.write("[Correctness]\n")
        f.write(f"max_abs_diff_max: {correctness['max_abs_diff_max']:.6f}\n")
        f.write(f"max_abs_diff_mean: {correctness['max_abs_diff_mean']:.6f}\n")
        f.write(f"mean_abs_diff_mean: {correctness['mean_abs_diff_mean']:.6f}\n")
        f.write(f"rmse_mean: {correctness['rmse_mean']:.6f}\n")
        f.write(f"cosine_similarity_mean: {correctness['cosine_similarity_mean']:.8f}\n")
        f.write(f"top1_agreement_mean: {correctness['top1_agreement_mean']:.6f}\n")
        f.write("\n")
        f.write("[CPU benchmark]\n")
        f.write(f"FP32 CPU avg latency: {fp32_bench['avg_ms']:.6f} ms")
        f.write(f"INT8 CPU avg latency: {int8_bench['avg_ms']:.6f} ms")
        f.write(f"Speedup: {speedup:.2f}x")
        f.write(f"Latency reduction: {latency_reduction:.1f}%\n")
        f.write(f"FP32 CPU samples/s: {fp32_bench['samples_per_second']:.3f}\n")
        f.write(f"INT8 CPU samples/s: {int8_bench['samples_per_second']:.3f}\n")
        f.write(f"FP32 CPU tokens/s: {fp32_bench['tokens_per_second']:.3f}\n")
        f.write(f"INT8 CPU tokens/s: {int8_bench['tokens_per_second']:.3f}\n")
        f.write("\n")
        f.write("[TensorRT INT8]\n")
        f.write("TensorRT INT8 was not force-run in this script. It is treated as an exploratory path requiring representative calibration data, calibration cache generation, INT8 engine build, and additional accuracy validation.\n")

    print()
    print("=" * 80)
    print("[Done]")
    print("=" * 80)
    print("Saved: c7_int8_results.json")
    print("Saved: c7_int8_summary.txt")


if __name__ == "__main__":
    main()
