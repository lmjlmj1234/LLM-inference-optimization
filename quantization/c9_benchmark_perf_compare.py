import os
import json
import time
import traceback
from pathlib import Path

import numpy as np
import onnxruntime as ort


SEED = 20260513
BATCH = 4
SEQ = 64
VOCAB_SIZE = 50257

WARMUP = int(os.environ.get("BENCH_WARMUP", "10"))
ITERS = int(os.environ.get("BENCH_ITERS", "100"))

INT8_MODEL = os.environ.get(
    "INT8_MODEL",
    "./quantization/results/distilgpt2_forward_int8_qdq_trt_patch_bias.onnx",
)

# 自动猜 FP32 / 原始 ONNX 模型路径。找不到就跳过 FP32/CUDA/TRT-FP16 对比。
FP32_CANDIDATES = [
    os.environ.get("FP32_MODEL", ""),
    "./quantization/results/distilgpt2_forward.onnx",
    "./quantization/results/distilgpt2.onnx",
    "./models/distilgpt2_forward.onnx",
    "./models/distilgpt2.onnx",
    "./distilgpt2_forward.onnx",
    "./distilgpt2.onnx",
]

RESULT_JSON = "c9_benchmark_perf_compare_results.json"
RESULT_CSV = "c9_benchmark_perf_compare_results.csv"


def find_fp32_model():
    for p in FP32_CANDIDATES:
        if p and Path(p).is_file():
            return p
    return None


def make_inputs():
    # 固定随机数范围和 seed
    rng = np.random.default_rng(SEED)
    input_ids = rng.integers(
        low=0,
        high=VOCAB_SIZE,
        size=(BATCH, SEQ),
        dtype=np.int64,
    )
    attention_mask = np.ones((BATCH, SEQ), dtype=np.int64)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
    }


def percentile(xs, p):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * p / 100.0
    f = int(np.floor(k))
    c = int(np.ceil(k))
    if f == c:
        return xs[f]
    return xs[f] * (c - k) + xs[c] * (k - f)


def summarize_times(times_ms):
    arr = np.array(times_ms, dtype=np.float64)
    return {
        "latency_ms_avg": float(np.mean(arr)),
        "latency_ms_min": float(np.min(arr)),
        "latency_ms_max": float(np.max(arr)),
        "latency_ms_p50": float(percentile(times_ms, 50)),
        "latency_ms_p90": float(percentile(times_ms, 90)),
        "latency_ms_p95": float(percentile(times_ms, 95)),
        "latency_ms_p99": float(percentile(times_ms, 99)),
        "throughput_samples_per_s": float((BATCH * 1000.0) / np.mean(arr)),
        "throughput_tokens_per_s": float((BATCH * SEQ * 1000.0) / np.mean(arr)),
    }


def make_session(model, providers, provider_options=None, disable_ort_opt=False):
    so = ort.SessionOptions()
    if disable_ort_opt:
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    else:
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    so.intra_op_num_threads = int(os.environ.get("ORT_INTRA_THREADS", "0"))
    so.inter_op_num_threads = int(os.environ.get("ORT_INTER_THREADS", "0"))

    t0 = time.perf_counter()
    if provider_options is None:
        sess = ort.InferenceSession(
            model,
            sess_options=so,
            providers=providers,
        )
    else:
        sess = ort.InferenceSession(
            model,
            sess_options=so,
            providers=providers,
            provider_options=provider_options,
        )
    t1 = time.perf_counter()
    return sess, (t1 - t0) * 1000.0


def check_shape(sess):
    print("  session providers:", sess.get_providers())
    print("  inputs:")
    for x in sess.get_inputs():
        print("   ", x.name, x.shape, x.type)
    print("  outputs:")
    for x in sess.get_outputs():
        print("   ", x.name, x.shape, x.type)


def benchmark_case(name, model, providers, provider_options=None, disable_ort_opt=False):
    print("=" * 100)
    print("CASE:", name)
    print("MODEL:", model)
    print("PROVIDERS:", providers)
    print("DISABLE_ORT_OPT:", disable_ort_opt)
    if provider_options:
        print("PROVIDER_OPTIONS:")
        for po in provider_options:
            print(" ", po)

    feeds = make_inputs()

    try:
        sess, session_create_ms = make_session(
            model=model,
            providers=providers,
            provider_options=provider_options,
            disable_ort_opt=disable_ort_opt,
        )

        check_shape(sess)

        active_providers = sess.get_providers()

        # 防止 TensorRT 假成功
        if "TRT" in name.upper() and "TensorrtExecutionProvider" not in active_providers:
            raise RuntimeError(
                f"{name}: TensorRTExecutionProvider is not active. Active providers = {active_providers}"
            )

        # warmup
        for _ in range(WARMUP):
            y = sess.run(None, feeds)

        # 检查输出，避免空跑
        out = y[0]
        out_shape = tuple(out.shape)
        out_dtype = str(out.dtype)
        out_sample = out.reshape(-1)[:8].astype(np.float32).tolist()

        times_ms = []
        for _ in range(ITERS):
            t0 = time.perf_counter()
            y = sess.run(None, feeds)
            t1 = time.perf_counter()
            times_ms.append((t1 - t0) * 1000.0)

        stats = summarize_times(times_ms)

        result = {
            "name": name,
            "status": "OK",
            "model": model,
            "requested_providers": providers,
            "active_providers": active_providers,
            "disable_ort_opt": disable_ort_opt,
            "session_create_ms": session_create_ms,
            "warmup": WARMUP,
            "iters": ITERS,
            "seed": SEED,
            "batch": BATCH,
            "seq": SEQ,
            "vocab_size": VOCAB_SIZE,
            "input_ids_range": f"[0, {VOCAB_SIZE})",
            "output_shape": out_shape,
            "output_dtype": out_dtype,
            "output_sample_first8": out_sample,
            **stats,
        }

        print("RESULT OK:")
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return result

    except Exception as e:
        result = {
            "name": name,
            "status": "FAIL",
            "model": model,
            "requested_providers": providers,
            "disable_ort_opt": disable_ort_opt,
            "error": repr(e),
            "traceback": traceback.format_exc(),
        }
        print("RESULT FAIL:")
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return result


def write_results(results):
    with open(RESULT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    fields = [
        "name",
        "status",
        "latency_ms_avg",
        "latency_ms_min",
        "latency_ms_p50",
        "latency_ms_p90",
        "latency_ms_p95",
        "latency_ms_p99",
        "throughput_samples_per_s",
        "throughput_tokens_per_s",
        "session_create_ms",
        "active_providers",
        "model",
        "error",
    ]

    with open(RESULT_CSV, "w", encoding="utf-8") as f:
        f.write(",".join(fields) + "\n")
        for r in results:
            row = []
            for k in fields:
                v = r.get(k, "")
                if isinstance(v, list):
                    v = "|".join(map(str, v))
                else:
                    v = str(v)
                v = v.replace("\n", " ").replace(",", ";")
                row.append(v)
            f.write(",".join(row) + "\n")

    print("=" * 100)
    print("Saved:")
    print(" ", RESULT_JSON)
    print(" ", RESULT_CSV)


def main():
    print("ONNX Runtime version:", ort.__version__)
    print("Available providers:", ort.get_available_providers())
    print("WARMUP:", WARMUP)
    print("ITERS:", ITERS)
    print("SEED:", SEED)
    print("INPUT:")
    print("  input_ids shape:", (BATCH, SEQ), "dtype=int64", f"range=[0,{VOCAB_SIZE})")
    print("  attention_mask shape:", (BATCH, SEQ), "dtype=int64", "all ones")
    print("INT8_MODEL:", INT8_MODEL)

    if not Path(INT8_MODEL).is_file():
        raise FileNotFoundError(f"INT8_MODEL not found: {INT8_MODEL}")

    fp32_model = find_fp32_model()
    print("FP32_MODEL:", fp32_model if fp32_model else "NOT FOUND, skip FP32 cases")

    results = []

    # 1. INT8 QDQ on CPU
    # 注意：这是 INT8 QDQ 模型跑 CPU，不代表高性能，只作为参考。
    results.append(
        benchmark_case(
            name="INT8_QDQ_CPU_EP",
            model=INT8_MODEL,
            providers=["CPUExecutionProvider"],
            provider_options=None,
            disable_ort_opt=True,
        )
    )

    # 2. INT8 QDQ on CUDA
    if "CUDAExecutionProvider" in ort.get_available_providers():
        results.append(
            benchmark_case(
                name="INT8_QDQ_CUDA_EP",
                model=INT8_MODEL,
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                provider_options=[{}, {}],
                disable_ort_opt=True,
            )
        )

    # 3. INT8 QDQ on TensorRT lowmem baseline
    if "TensorrtExecutionProvider" in ort.get_available_providers():
        trt_int8_options = {
            "trt_int8_enable": "True",
            "trt_fp16_enable": "True",
            "trt_engine_cache_enable": "True",
            "trt_engine_cache_path": "./trt_engine_cache_int8_bench_level0_ws512m",
            "trt_timing_cache_enable": "True",
            "trt_builder_optimization_level": "0",
            "trt_max_workspace_size": str(512 << 20),
            "trt_profile_min_shapes": "input_ids:4x64,attention_mask:4x64",
            "trt_profile_opt_shapes": "input_ids:4x64,attention_mask:4x64",
            "trt_profile_max_shapes": "input_ids:4x64,attention_mask:4x64",
        }
        Path(trt_int8_options["trt_engine_cache_path"]).mkdir(parents=True, exist_ok=True)

        results.append(
            benchmark_case(
                name="INT8_QDQ_TRT_EP_level0_ws512m",
                model=INT8_MODEL,
                providers=[
                    "TensorrtExecutionProvider",
                    "CUDAExecutionProvider",
                    "CPUExecutionProvider",
                ],
                provider_options=[trt_int8_options, {}, {}],
                disable_ort_opt=True,
            )
        )

    # 4. 如果有 FP32 模型，测 FP32 CUDA
    if fp32_model and "CUDAExecutionProvider" in ort.get_available_providers():
        results.append(
            benchmark_case(
                name="FP32_ORIGINAL_CUDA_EP",
                model=fp32_model,
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                provider_options=[{}, {}],
                disable_ort_opt=False,
            )
        )

    # 5. 如果有 FP32 模型，测 TRT FP16
    if fp32_model and "TensorrtExecutionProvider" in ort.get_available_providers():
        trt_fp16_options = {
            "trt_fp16_enable": "True",
            "trt_engine_cache_enable": "True",
            "trt_engine_cache_path": "./trt_engine_cache_fp16_bench_level0_ws512m",
            "trt_timing_cache_enable": "True",
            "trt_builder_optimization_level": "0",
            "trt_max_workspace_size": str(512 << 20),
            "trt_profile_min_shapes": "input_ids:4x64,attention_mask:4x64",
            "trt_profile_opt_shapes": "input_ids:4x64,attention_mask:4x64",
            "trt_profile_max_shapes": "input_ids:4x64,attention_mask:4x64",
        }
        Path(trt_fp16_options["trt_engine_cache_path"]).mkdir(parents=True, exist_ok=True)

        results.append(
            benchmark_case(
                name="FP32_ORIGINAL_TRT_FP16_EP_level0_ws512m",
                model=fp32_model,
                providers=[
                    "TensorrtExecutionProvider",
                    "CUDAExecutionProvider",
                    "CPUExecutionProvider",
                ],
                provider_options=[trt_fp16_options, {}, {}],
                disable_ort_opt=False,
            )
        )

    write_results(results)

    print("=" * 100)
    print("SUMMARY")
    ok = [r for r in results if r.get("status") == "OK"]
    ok = sorted(ok, key=lambda x: x.get("latency_ms_avg", 1e30))
    for r in ok:
        print(
            f"{r['name']:45s} "
            f"avg={r['latency_ms_avg']:.3f} ms  "
            f"p50={r['latency_ms_p50']:.3f} ms  "
            f"p95={r['latency_ms_p95']:.3f} ms  "
            f"tok/s={r['throughput_tokens_per_s']:.1f}"
        )

    fail = [r for r in results if r.get("status") != "OK"]
    if fail:
        print("=" * 100)
        print("FAILED CASES")
        for r in fail:
            print(r["name"], "=>", r.get("error"))


if __name__ == "__main__":
    main()
