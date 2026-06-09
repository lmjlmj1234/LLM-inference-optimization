import os
import sys
import csv
import json
import time
import shutil
import argparse
import platform
import subprocess
from datetime import datetime

import numpy as np
import onnxruntime as ort


def now_str():
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def run_cmd(cmd):
    try:
        out = subprocess.check_output(cmd, shell=True, stderr=subprocess.STDOUT, text=True, timeout=10)
        return out.strip()
    except Exception as e:
        return f"ERROR: {repr(e)}"


def find_onnx_model():
    candidates = []
    for root, dirs, files in os.walk("."):
        for f in files:
            if f.endswith(".onnx"):
                path = os.path.join(root, f)
                candidates.append(path)

    if not candidates:
        return None

    # 优先选择 quantization/results 下面的模型
    preferred = [p for p in candidates if "quantization/results" in p]
    if preferred:
        candidates = preferred

    # 优先选择文件较大的 ONNX
    candidates.sort(key=lambda p: os.path.getsize(p), reverse=True)
    return candidates[0]


def human_bytes(n):
    n = float(n)
    units = ["B", "KB", "MB", "GB", "TB"]
    for u in units:
        if n < 1024:
            return f"{n:.2f}{u}"
        n /= 1024
    return f"{n:.2f}PB"


def list_cache_files(cache_path):
    files = []
    if not cache_path or not os.path.exists(cache_path):
        return files

    for root, dirs, filenames in os.walk(cache_path):
        for f in filenames:
            p = os.path.join(root, f)
            try:
                size = os.path.getsize(p)
            except Exception:
                size = -1
            files.append({
                "path": p,
                "size_bytes": size,
                "size_human": human_bytes(size) if size >= 0 else "unknown",
                "mtime": datetime.fromtimestamp(os.path.getmtime(p)).isoformat() if os.path.exists(p) else None,
            })

    files.sort(key=lambda x: x["path"])
    return files


def percentile_ms(values_sec, p):
    return float(np.percentile(np.array(values_sec) * 1000.0, p))


def summarize_times(times_sec):
    arr = np.array(times_sec, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "avg_ms": float(np.mean(arr) * 1000.0),
        "min_ms": float(np.min(arr) * 1000.0),
        "max_ms": float(np.max(arr) * 1000.0),
        "p50_ms": percentile_ms(arr, 50),
        "p90_ms": percentile_ms(arr, 90),
        "p95_ms": percentile_ms(arr, 95),
        "p99_ms": percentile_ms(arr, 99),
        "std_ms": float(np.std(arr) * 1000.0),
    }


def resolve_dim(d, default_batch, default_seq):
    if isinstance(d, int) and d > 0:
        return d

    s = str(d).lower()
    if "batch" in s:
        return default_batch
    if "seq" in s or "length" in s:
        return default_seq

    # 兜底：动态维一般按 seq_len 处理
    return default_seq


def make_feed(session, batch_size, seq_len, vocab_size=50257):
    feed = {}

    for inp in session.get_inputs():
        name = inp.name
        shape = inp.shape
        typ = inp.type

        fixed_shape = []
        for d in shape:
            fixed_shape.append(resolve_dim(d, batch_size, seq_len))

        # 常见 LLM 输入
        if typ == "tensor(int64)":
            dtype = np.int64
            if "input_ids" in name:
                data = np.random.randint(0, min(vocab_size, 32000), size=fixed_shape, dtype=dtype)
            elif "attention_mask" in name:
                data = np.ones(fixed_shape, dtype=dtype)
            elif "position" in name:
                data = np.arange(fixed_shape[-1], dtype=dtype)
                data = np.broadcast_to(data, fixed_shape).copy()
            else:
                data = np.ones(fixed_shape, dtype=dtype)

        elif typ == "tensor(int32)":
            dtype = np.int32
            data = np.ones(fixed_shape, dtype=dtype)

        elif typ == "tensor(float16)":
            dtype = np.float16
            data = np.random.randn(*fixed_shape).astype(dtype)

        elif typ == "tensor(float)":
            dtype = np.float32
            data = np.random.randn(*fixed_shape).astype(dtype)

        elif typ == "tensor(bool)":
            dtype = np.bool_
            data = np.ones(fixed_shape, dtype=dtype)

        else:
            raise RuntimeError(f"Unsupported input type: name={name}, type={typ}, shape={shape}")

        feed[name] = data

    return feed


def build_session(model_path, providers, log_level=2, enable_profiling=False):
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.log_severity_level = log_level
    so.enable_profiling = enable_profiling

    t0 = time.perf_counter()
    sess = ort.InferenceSession(
        model_path,
        sess_options=so,
        providers=providers,
    )
    t1 = time.perf_counter()

    return sess, t1 - t0


def benchmark_one(
    name,
    model_path,
    providers,
    batch_size,
    seq_len,
    warmup,
    iters,
    cache_path=None,
    log_level=2,
    skip_run=False,
):
    print("\n" + "=" * 100)
    print(f"[Benchmark] {name}")
    print("=" * 100)
    print("Providers request:", providers)

    result = {
        "name": name,
        "model_path": model_path,
        "providers_request": str(providers),
        "batch_size": batch_size,
        "seq_len": seq_len,
        "warmup": warmup,
        "iters": iters,
        "cache_path": cache_path,
        "start_time": datetime.now().isoformat(),
        "success": False,
        "error": None,
    }

    cache_before = list_cache_files(cache_path) if cache_path else []
    result["cache_files_before"] = cache_before

    try:
        sess, create_sec = build_session(
            model_path=model_path,
            providers=providers,
            log_level=log_level,
            enable_profiling=False,
        )

        actual_providers = sess.get_providers()
        provider_options = sess.get_provider_options()

        print("Session providers:", actual_providers)
        print(f"Session creation time: {create_sec:.6f} sec")

        result["session_providers"] = actual_providers
        result["provider_options"] = provider_options
        result["session_creation_sec"] = float(create_sec)

        input_info = []
        output_info = []

        print("Inputs:")
        for x in sess.get_inputs():
            print(f"  {x.name} {x.shape} {x.type}")
            input_info.append({
                "name": x.name,
                "shape": [str(v) for v in x.shape],
                "type": x.type,
            })

        print("Outputs:")
        for x in sess.get_outputs():
            print(f"  {x.name} {x.shape} {x.type}")
            output_info.append({
                "name": x.name,
                "shape": [str(v) for v in x.shape],
                "type": x.type,
            })

        result["inputs"] = input_info
        result["outputs"] = output_info

        if skip_run:
            result["success"] = True
            result["skipped_run"] = True
            return result

        feed = make_feed(sess, batch_size=batch_size, seq_len=seq_len)

        # first inference
        print("Running first inference...")
        t0 = time.perf_counter()
        outs = sess.run(None, feed)
        t1 = time.perf_counter()
        first_sec = t1 - t0
        print(f"First inference: {first_sec * 1000.0:.6f} ms")

        result["first_inference_ms"] = float(first_sec * 1000.0)
        result["output_runtime"] = [
            {
                "shape": list(o.shape) if hasattr(o, "shape") else None,
                "dtype": str(o.dtype) if hasattr(o, "dtype") else str(type(o)),
            }
            for o in outs
        ]

        # warmup
        print(f"Warmup: {warmup} iterations")
        warmup_times = []
        for i in range(warmup):
            t0 = time.perf_counter()
            _ = sess.run(None, feed)
            t1 = time.perf_counter()
            warmup_times.append(t1 - t0)

        if warmup_times:
            warmup_summary = summarize_times(warmup_times)
        else:
            warmup_summary = None

        result["warmup_summary"] = warmup_summary

        # benchmark
        print(f"Benchmark: {iters} iterations")
        bench_times = []
        for i in range(iters):
            t0 = time.perf_counter()
            _ = sess.run(None, feed)
            t1 = time.perf_counter()
            bench_times.append(t1 - t0)

        summary = summarize_times(bench_times)
        samples_per_sec = batch_size / (summary["avg_ms"] / 1000.0)
        summary["samples_per_sec"] = float(samples_per_sec)

        result["benchmark_summary"] = summary
        result["success"] = True

        print("Result:")
        print(f"  avg_ms: {summary['avg_ms']:.6f}")
        print(f"  min_ms: {summary['min_ms']:.6f}")
        print(f"  p50_ms: {summary['p50_ms']:.6f}")
        print(f"  p90_ms: {summary['p90_ms']:.6f}")
        print(f"  p95_ms: {summary['p95_ms']:.6f}")
        print(f"  p99_ms: {summary['p99_ms']:.6f}")
        print(f"  max_ms: {summary['max_ms']:.6f}")
        print(f"  samples_per_sec: {summary['samples_per_sec']:.6f}")

        cache_after = list_cache_files(cache_path) if cache_path else []
        result["cache_files_after"] = cache_after

        if cache_path:
            print("Cache files after:")
            if cache_after:
                for f in cache_after:
                    print(f"  {f['path']}  {f['size_human']}")
            else:
                print("  <empty>")

        return result

    except Exception as e:
        print(f"[ERROR] {name}: {repr(e)}")
        result["success"] = False
        result["error"] = repr(e)
        return result

    finally:
        result["end_time"] = datetime.now().isoformat()


def write_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def write_csv(path, results):
    rows = []
    for r in results:
        s = r.get("benchmark_summary") or {}
        row = {
            "name": r.get("name"),
            "success": r.get("success"),
            "error": r.get("error"),
            "session_creation_sec": r.get("session_creation_sec"),
            "first_inference_ms": r.get("first_inference_ms"),
            "avg_ms": s.get("avg_ms"),
            "min_ms": s.get("min_ms"),
            "p50_ms": s.get("p50_ms"),
            "p90_ms": s.get("p90_ms"),
            "p95_ms": s.get("p95_ms"),
            "p99_ms": s.get("p99_ms"),
            "max_ms": s.get("max_ms"),
            "std_ms": s.get("std_ms"),
            "samples_per_sec": s.get("samples_per_sec"),
            "batch_size": r.get("batch_size"),
            "seq_len": r.get("seq_len"),
            "session_providers": "|".join(r.get("session_providers") or []),
            "cache_path": r.get("cache_path"),
        }
        rows.append(row)

    fieldnames = [
        "name",
        "success",
        "error",
        "session_creation_sec",
        "first_inference_ms",
        "avg_ms",
        "min_ms",
        "p50_ms",
        "p90_ms",
        "p95_ms",
        "p99_ms",
        "max_ms",
        "std_ms",
        "samples_per_sec",
        "batch_size",
        "seq_len",
        "session_providers",
        "cache_path",
    ]

    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_final_table(results):
    print("\n" + "=" * 120)
    print("FINAL SUMMARY")
    print("=" * 120)
    header = (
        f"{'name':35s} "
        f"{'create_s':>10s} "
        f"{'first_ms':>12s} "
        f"{'avg_ms':>12s} "
        f"{'p50_ms':>12s} "
        f"{'p95_ms':>12s} "
        f"{'samples/s':>12s} "
        f"{'success':>8s}"
    )
    print(header)
    print("-" * len(header))

    for r in results:
        s = r.get("benchmark_summary") or {}
        print(
            f"{str(r.get('name'))[:35]:35s} "
            f"{float(r.get('session_creation_sec') or 0):10.4f} "
            f"{float(r.get('first_inference_ms') or 0):12.4f} "
            f"{float(s.get('avg_ms') or 0):12.4f} "
            f"{float(s.get('p50_ms') or 0):12.4f} "
            f"{float(s.get('p95_ms') or 0):12.4f} "
            f"{float(s.get('samples_per_sec') or 0):12.4f} "
            f"{str(r.get('success')):>8s}"
        )

    print("=" * 120)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=None, help="ONNX model path")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--cpu-iters", type=int, default=20, help="CPU may be slow, use fewer iterations")
    parser.add_argument("--cpu-warmup", type=int, default=3)
    parser.add_argument("--skip-cpu", action="store_true")
    parser.add_argument("--trt-cache", type=str, default="quantization/results/c7_deployment_optimization/trt_cache")
    parser.add_argument("--trt-cold-cache", type=str, default="/tmp/ort_trt_cold_cache_benchmark")
    parser.add_argument("--output-dir", type=str, default="benchmark_results")
    parser.add_argument("--log-level", type=int, default=2, help="ORT log severity. 0 verbose, 1 info, 2 warning, 3 error")
    parser.add_argument("--trt-min-subgraph-size", type=int, default=1)
    parser.add_argument("--trt-builder-optimization-level", type=int, default=3)
    parser.add_argument("--trt-detailed-build-log", action="store_true")

    parser.add_argument(
        "--trt-cuda-graph-enable",
        action="store_true",
        help="Enable TensorRT CUDA Graph in TensorRT Execution Provider",
    )

    parser.add_argument(
        "--trt-fixed-profile",
        action="store_true",
        help="Use fixed TensorRT profile based on current --batch-size and --seq-len",
    )

    parser.add_argument(
        "--trt-profile-min-shapes",
        type=str,
        default="",
        help="TensorRT profile min shapes, e.g. input_ids:4x64,attention_mask:4x64",
    )

    parser.add_argument(
        "--trt-profile-opt-shapes",
        type=str,
        default="",
        help="TensorRT profile opt shapes, e.g. input_ids:4x64,attention_mask:4x64",
    )

    parser.add_argument(
        "--trt-profile-max-shapes",
        type=str,
        default="",
        help="TensorRT profile max shapes, e.g. input_ids:4x64,attention_mask:4x64",
    )



    args = parser.parse_args()

    model_path = args.model or find_onnx_model()
    if not model_path:
        raise RuntimeError("No ONNX model found. Please use --model /path/to/model.onnx")

    model_path = os.path.abspath(model_path)
    trt_cache = os.path.abspath(os.path.expanduser(args.trt_cache))
    trt_cold_cache = os.path.abspath(os.path.expanduser(args.trt_cold_cache))

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(trt_cache, exist_ok=True)

    # 冷启动 cache 每次删除，确保测试 TensorRT 首次 build
    if os.path.exists(trt_cold_cache):
        shutil.rmtree(trt_cold_cache)
    os.makedirs(trt_cold_cache, exist_ok=True)

    run_id = now_str()
    json_path = os.path.join(args.output_dir, f"ort_benchmark_{run_id}.json")
    csv_path = os.path.join(args.output_dir, f"ort_benchmark_{run_id}.csv")

    print("=" * 100)
    print("ONNX Runtime Provider Benchmark")
    print("=" * 100)
    print("Run ID:", run_id)
    print("Model:", model_path)
    print("Model size:", human_bytes(os.path.getsize(model_path)))
    print("Output dir:", os.path.abspath(args.output_dir))
    print("TRT cache:", trt_cache)
    print("TRT cold cache:", trt_cold_cache)
    print("Batch size:", args.batch_size)
    print("Seq len:", args.seq_len)
    print("Warmup:", args.warmup)
    print("Iters:", args.iters)
    print("ONNX Runtime:", ort.__version__)
    print("Available providers:", ort.get_available_providers())
    print("Python:", sys.version)
    print("Platform:", platform.platform())
    print("nvidia-smi:")
    print(run_cmd("nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv,noheader"))
    print("=" * 100)

    metadata = {
        "run_id": run_id,
        "model_path": model_path,
        "model_size_bytes": os.path.getsize(model_path),
        "model_size_human": human_bytes(os.path.getsize(model_path)),
        "onnxruntime_version": ort.__version__,
        "available_providers": ort.get_available_providers(),
        "python": sys.version,
        "platform": platform.platform(),
        "nvidia_smi": run_cmd("nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv,noheader"),
        "args": vars(args),
    }

    results = []

    # 1. CPU EP
    if not args.skip_cpu:
        cpu_result = benchmark_one(
            name="CPU EP",
            model_path=model_path,
            providers=["CPUExecutionProvider"],
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            warmup=args.cpu_warmup,
            iters=args.cpu_iters,
            cache_path=None,
            log_level=args.log_level,
        )
        results.append(cpu_result)
    else:
        print("Skip CPU EP benchmark.")

    # 2. CUDA EP
    if "CUDAExecutionProvider" in ort.get_available_providers():
        cuda_result = benchmark_one(
            name="CUDA EP",
            model_path=model_path,
            providers=[
                (
                    "CUDAExecutionProvider",
                    {
                        "device_id": 0,
                        "cudnn_conv_algo_search": "EXHAUSTIVE",
                        "cudnn_conv_use_max_workspace": "1",
                        "do_copy_in_default_stream": "1",
                    },
                ),
                "CPUExecutionProvider",
            ],
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            warmup=args.warmup,
            iters=args.iters,
            cache_path=None,
            log_level=args.log_level,
        )
        results.append(cuda_result)
    else:
        print("CUDAExecutionProvider not available, skip.")

    # TensorRT options
    trt_common_options = {
        "device_id": 0,
        "trt_fp16_enable": True,
        "trt_engine_cache_enable": True,
        "trt_min_subgraph_size": args.trt_min_subgraph_size,
        "trt_builder_optimization_level": args.trt_builder_optimization_level,
    }

    # Enable TensorRT CUDA Graph
    if args.trt_cuda_graph_enable:
        trt_common_options["trt_cuda_graph_enable"] = True

    # Enable detailed TensorRT build log
    if args.trt_detailed_build_log:
        trt_common_options["trt_detailed_build_log"] = True

    # Fixed TensorRT profile for current batch/seq shape
    if args.trt_fixed_profile:
        fixed_profile = (
            f"input_ids:{args.batch_size}x{args.seq_len},"
            f"attention_mask:{args.batch_size}x{args.seq_len}"
        )
        trt_common_options["trt_profile_min_shapes"] = fixed_profile
        trt_common_options["trt_profile_opt_shapes"] = fixed_profile
        trt_common_options["trt_profile_max_shapes"] = fixed_profile

    # Manually specified TensorRT profiles have higher priority
    if args.trt_profile_min_shapes:
        trt_common_options["trt_profile_min_shapes"] = args.trt_profile_min_shapes

    if args.trt_profile_opt_shapes:
        trt_common_options["trt_profile_opt_shapes"] = args.trt_profile_opt_shapes

    if args.trt_profile_max_shapes:
        trt_common_options["trt_profile_max_shapes"] = args.trt_profile_max_shapes

    print("TensorRT common options:")
    for k, v in trt_common_options.items():
        print(f"  {k}: {v}")


    # 3. TensorRT EP 首次构建，使用空 cache
    if "TensorrtExecutionProvider" in ort.get_available_providers():
        trt_cold_options = dict(trt_common_options)
        trt_cold_options["trt_engine_cache_path"] = trt_cold_cache

        trt_cold_result = benchmark_one(
            name="TensorRT EP cold build",
            model_path=model_path,
            providers=[
                ("TensorrtExecutionProvider", trt_cold_options),
                (
                    "CUDAExecutionProvider",
                    {
                        "device_id": 0,
                        "cudnn_conv_algo_search": "EXHAUSTIVE",
                        "cudnn_conv_use_max_workspace": "1",
                        "do_copy_in_default_stream": "1",
                    },
                ),
                "CPUExecutionProvider",
            ],
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            warmup=args.warmup,
            iters=args.iters,
            cache_path=trt_cold_cache,
            log_level=args.log_level,
        )
        results.append(trt_cold_result)

        # 4. TensorRT EP cache 命中，使用正式 cache
        # 如果正式 cache 为空，第一次运行会构建；如果已有你刚才生成的 .engine，则直接命中
        trt_hit_options = dict(trt_common_options)
        trt_hit_options["trt_engine_cache_path"] = trt_cache

        trt_hit_result = benchmark_one(
            name="TensorRT EP cache hit",
            model_path=model_path,
            providers=[
                ("TensorrtExecutionProvider", trt_hit_options),
                (
                    "CUDAExecutionProvider",
                    {
                        "device_id": 0,
                        "cudnn_conv_algo_search": "EXHAUSTIVE",
                        "cudnn_conv_use_max_workspace": "1",
                        "do_copy_in_default_stream": "1",
                    },
                ),
                "CPUExecutionProvider",
            ],
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            warmup=args.warmup,
            iters=args.iters,
            cache_path=trt_cache,
            log_level=args.log_level,
        )
        results.append(trt_hit_result)

    else:
        print("TensorrtExecutionProvider not available, skip.")

    all_data = {
        "metadata": metadata,
        "results": results,
    }

    write_json(json_path, all_data)
    write_csv(csv_path, results)

    print_final_table(results)

    print("\nSaved:")
    print("  JSON:", json_path)
    print("  CSV :", csv_path)

    print("\nPlease send me:")
    print(f"  cat {csv_path}")
    print(f"  or upload/paste {json_path}")


if __name__ == "__main__":
    main()
