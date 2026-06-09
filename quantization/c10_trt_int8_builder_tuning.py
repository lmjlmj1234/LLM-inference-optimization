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

RESULT_JSON = "c10_trt_int8_builder_tuning_results.json"
RESULT_CSV = "c10_trt_int8_builder_tuning_results.csv"


# 你可以按需删掉后面更激进的配置
CONFIGS = [
    {
        "name": "int8_trt_level0_ws512m",
        "builder_level": "0",
        "workspace_bytes": 512 << 20,
    },
    {
        "name": "int8_trt_level1_ws512m",
        "builder_level": "1",
        "workspace_bytes": 512 << 20,
    },
    {
        "name": "int8_trt_level1_ws1g",
        "builder_level": "1",
        "workspace_bytes": 1 << 30,
    },
    {
        "name": "int8_trt_level2_ws1g",
        "builder_level": "2",
        "workspace_bytes": 1 << 30,
    },
    {
        "name": "int8_trt_level3_ws2g",
        "builder_level": "3",
        "workspace_bytes": 2 << 30,
    },
]


def make_inputs():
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


def dir_size_bytes(path):
    p = Path(path)
    if not p.exists():
        return 0
    total = 0
    for f in p.rglob("*"):
        if f.is_file():
            total += f.stat().st_size
    return total


def benchmark_config(cfg):
    name = cfg["name"]
    level = cfg["builder_level"]
    workspace_bytes = cfg["workspace_bytes"]
    workspace_mb = workspace_bytes / 1024 / 1024

    cache_dir = f"./trt_engine_cache_tuning_{name}"
    Path(cache_dir).mkdir(parents=True, exist_ok=True)

    print("=" * 100)
    print("CONFIG:", name)
    print("builder_level:", level)
    print("workspace:", workspace_bytes, f"({workspace_mb:.0f} MB)")
    print("cache_dir:", cache_dir)

    feeds = make_inputs()

    trt_options = {
        "trt_int8_enable": "True",
        "trt_fp16_enable": "True",

        "trt_engine_cache_enable": "True",
        "trt_engine_cache_path": cache_dir,
        "trt_timing_cache_enable": "True",

        "trt_builder_optimization_level": level,
        "trt_max_workspace_size": str(workspace_bytes),

        "trt_profile_min_shapes": "input_ids:4x64,attention_mask:4x64",
        "trt_profile_opt_shapes": "input_ids:4x64,attention_mask:4x64",
        "trt_profile_max_shapes": "input_ids:4x64,attention_mask:4x64",
    }

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL

    try:
        t_create0 = time.perf_counter()
        sess = ort.InferenceSession(
            INT8_MODEL,
            sess_options=so,
            providers=[
                "TensorrtExecutionProvider",
                "CUDAExecutionProvider",
                "CPUExecutionProvider",
            ],
            provider_options=[trt_options, {}, {}],
        )
        t_create1 = time.perf_counter()
        session_create_ms = (t_create1 - t_create0) * 1000.0

        active_providers = sess.get_providers()
        print("active providers:", active_providers)

        if "TensorrtExecutionProvider" not in active_providers:
            raise RuntimeError(
                f"TensorRTExecutionProvider is not active. active_providers={active_providers}"
            )

        for x in sess.get_inputs():
            print("input:", x.name, x.shape, x.type)
        for x in sess.get_outputs():
            print("output:", x.name, x.shape, x.type)

        # warmup
        for _ in range(WARMUP):
            y = sess.run(None, feeds)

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
        cache_size = dir_size_bytes(cache_dir)

        result = {
            "name": name,
            "status": "OK",
            "model": INT8_MODEL,
            "builder_level": level,
            "workspace_bytes": workspace_bytes,
            "workspace_mb": workspace_mb,
            "cache_dir": cache_dir,
            "cache_size_bytes": cache_size,
            "active_providers": active_providers,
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
            "model": INT8_MODEL,
            "builder_level": level,
            "workspace_bytes": workspace_bytes,
            "workspace_mb": workspace_mb,
            "cache_dir": cache_dir,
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
        "builder_level",
        "workspace_mb",
        "latency_ms_avg",
        "latency_ms_min",
        "latency_ms_p50",
        "latency_ms_p90",
        "latency_ms_p95",
        "latency_ms_p99",
        "throughput_samples_per_s",
        "throughput_tokens_per_s",
        "session_create_ms",
        "cache_size_bytes",
        "active_providers",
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
    print("INT8_MODEL:", INT8_MODEL)
    print("WARMUP:", WARMUP)
    print("ITERS:", ITERS)
    print("SEED:", SEED)
    print("INPUT:")
    print("  input_ids shape:", (BATCH, SEQ), "dtype=int64", f"range=[0,{VOCAB_SIZE})")
    print("  attention_mask shape:", (BATCH, SEQ), "dtype=int64", "all ones")

    if not Path(INT8_MODEL).is_file():
        raise FileNotFoundError(f"INT8_MODEL not found: {INT8_MODEL}")

    if "TensorrtExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("TensorrtExecutionProvider is not available.")

    results = []

    for cfg in CONFIGS:
        result = benchmark_config(cfg)
        results.append(result)

    write_results(results)

    print("=" * 100)
    print("SUMMARY")
    ok = [r for r in results if r.get("status") == "OK"]
    ok = sorted(ok, key=lambda x: x.get("latency_ms_avg", 1e30))

    for r in ok:
        print(
            f"{r['name']:30s} "
            f"level={r['builder_level']} "
            f"ws={r['workspace_mb']:.0f}MB "
            f"avg={r['latency_ms_avg']:.3f} ms "
            f"p50={r['latency_ms_p50']:.3f} ms "
            f"p95={r['latency_ms_p95']:.3f} ms "
            f"tok/s={r['throughput_tokens_per_s']:.1f} "
            f"create={r['session_create_ms']:.1f} ms"
        )

    fail = [r for r in results if r.get("status") != "OK"]
    if fail:
        print("=" * 100)
        print("FAILED CONFIGS")
        for r in fail:
            print(
                r["name"],
                "level=",
                r.get("builder_level"),
                "workspace_mb=",
                r.get("workspace_mb"),
                "error=",
                r.get("error"),
            )


if __name__ == "__main__":
    main()
