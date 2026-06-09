import os
import json
import time
import argparse
import numpy as np
import onnxruntime as ort
from collections import defaultdict, Counter


def percentile(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100.0
    f = int(np.floor(k))
    c = int(np.ceil(k))
    if f == c:
        return xs[f]
    return xs[f] * (c - k) + xs[c] * (k - f)


def make_inputs(batch, seq_len):
    # GPT2 vocab size 50257
    input_ids = np.random.randint(0, 50257, size=(batch, seq_len), dtype=np.int64)
    attention_mask = np.ones((batch, seq_len), dtype=np.int64)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
    }


def summarize_profile(profile_path):
    print()
    print("=" * 80)
    print("[ORT PROFILE SUMMARY]")
    print("=" * 80)
    print("profile:", profile_path)

    with open(profile_path, "r") as f:
        data = json.load(f)

    node_events = []
    all_cats = Counter()

    for e in data:
        all_cats[e.get("cat", "UNKNOWN")] += 1
        if e.get("cat") == "Node":
            args = e.get("args", {}) or {}
            dur = e.get("dur", 0) or 0
            node_events.append({
                "name": e.get("name", ""),
                "dur_us": dur,
                "provider": args.get("provider", "UNKNOWN"),
                "op_name": args.get("op_name", "UNKNOWN"),
                "output_type_shape": args.get("output_type_shape", ""),
                "input_type_shape": args.get("input_type_shape", ""),
            })

    print()
    print("[Event categories]")
    for k, v in all_cats.most_common():
        print(f"{k}: {v}")

    if not node_events:
        print()
        print("No Node events found. Profiling may not include kernel-level events.")
        return

    total_node_us = sum(e["dur_us"] for e in node_events)

    by_provider = defaultdict(lambda: {"count": 0, "dur_us": 0})
    by_op = defaultdict(lambda: {"count": 0, "dur_us": 0})
    by_name = defaultdict(lambda: {"count": 0, "dur_us": 0})

    for e in node_events:
        by_provider[e["provider"]]["count"] += 1
        by_provider[e["provider"]]["dur_us"] += e["dur_us"]

        by_op[e["op_name"]]["count"] += 1
        by_op[e["op_name"]]["dur_us"] += e["dur_us"]

        by_name[e["name"]]["count"] += 1
        by_name[e["name"]]["dur_us"] += e["dur_us"]

    print()
    print("[By provider]")
    for provider, s in sorted(by_provider.items(), key=lambda x: x[1]["dur_us"], reverse=True):
        pct = 100.0 * s["dur_us"] / total_node_us if total_node_us else 0
        print(f"{provider:30s} count={s['count']:6d} dur_ms={s['dur_us']/1000.0:10.3f} pct={pct:6.2f}%")

    print()
    print("[Top op types]")
    for op, s in sorted(by_op.items(), key=lambda x: x[1]["dur_us"], reverse=True)[:30]:
        pct = 100.0 * s["dur_us"] / total_node_us if total_node_us else 0
        print(f"{op:30s} count={s['count']:6d} dur_ms={s['dur_us']/1000.0:10.3f} pct={pct:6.2f}%")

    print()
    print("[Top node names]")
    for name, s in sorted(by_name.items(), key=lambda x: x[1]["dur_us"], reverse=True)[:30]:
        pct = 100.0 * s["dur_us"] / total_node_us if total_node_us else 0
        print(f"{name[:80]:80s} count={s['count']:6d} dur_ms={s['dur_us']/1000.0:10.3f} pct={pct:6.2f}%")

    print()
    print("[Slowest individual node events]")
    for e in sorted(node_events, key=lambda x: x["dur_us"], reverse=True)[:30]:
        print(
            f"dur_ms={e['dur_us']/1000.0:9.3f} "
            f"provider={e['provider']:<28s} "
            f"op={e['op_name']:<20s} "
            f"name={e['name'][:100]}"
        )


def build_providers(args):
    cuda_options = {
        "device_id": 0,
        "cudnn_conv_algo_search": "EXHAUSTIVE",
        "cudnn_conv_use_max_workspace": "1",
        "do_copy_in_default_stream": "1",
    }

    if args.provider == "cuda":
        return [
            ("CUDAExecutionProvider", cuda_options),
            "CPUExecutionProvider",
        ]

    if args.provider == "trt":
        os.makedirs(args.trt_cache, exist_ok=True)

        trt_options = {
            "device_id": 0,
            "trt_fp16_enable": "True",
            "trt_engine_cache_enable": "True",
            "trt_engine_cache_path": args.trt_cache,
            "trt_min_subgraph_size": "1",
            "trt_builder_optimization_level": str(args.trt_builder_optimization_level),
        }

        if args.fixed_profile:
            shape = f"input_ids:{args.batch}x{args.seq_len},attention_mask:{args.batch}x{args.seq_len}"
            trt_options["trt_profile_min_shapes"] = shape
            trt_options["trt_profile_opt_shapes"] = shape
            trt_options["trt_profile_max_shapes"] = shape

        if args.cuda_graph:
            trt_options["trt_cuda_graph_enable"] = "True"

        if args.dump_subgraphs:
            trt_options["trt_dump_subgraphs"] = "True"

        return [
            ("TensorrtExecutionProvider", trt_options),
            ("CUDAExecutionProvider", cuda_options),
            "CPUExecutionProvider",
        ]

    raise ValueError(args.provider)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--provider", choices=["cuda", "trt"], required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--seq-len", type=int, required=True)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--trt-cache", default="./ort_trt_profile_cache")
    parser.add_argument("--fixed-profile", action="store_true")
    parser.add_argument("--cuda-graph", action="store_true")
    parser.add_argument("--dump-subgraphs", action="store_true")
    parser.add_argument("--trt-builder-optimization-level", type=int, default=3)
    parser.add_argument("--log-level", type=int, default=1)
    args = parser.parse_args()

    print("=" * 80)
    print("[CONFIG]")
    print("=" * 80)
    print("model:", args.model)
    print("provider:", args.provider)
    print("batch:", args.batch)
    print("seq_len:", args.seq_len)
    print("warmup:", args.warmup)
    print("iters:", args.iters)
    print("fixed_profile:", args.fixed_profile)
    print("cuda_graph:", args.cuda_graph)
    print("trt_cache:", args.trt_cache)
    print("available providers:", ort.get_available_providers())

    so = ort.SessionOptions()
    so.enable_profiling = True
    so.log_severity_level = args.log_level
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    providers = build_providers(args)

    print()
    print("=" * 80)
    print("[CREATE SESSION]")
    print("=" * 80)
    print("providers request:", providers)

    t0 = time.perf_counter()
    sess = ort.InferenceSession(args.model, sess_options=so, providers=providers)
    t1 = time.perf_counter()

    print("session providers:", sess.get_providers())
    print("provider options:", sess.get_provider_options())
    print(f"session_creation_sec: {t1 - t0:.6f}")

    feed = make_inputs(args.batch, args.seq_len)

    print()
    print("=" * 80)
    print("[FIRST RUN]")
    print("=" * 80)
    t0 = time.perf_counter()
    out = sess.run(None, feed)
    t1 = time.perf_counter()
    print(f"first_inference_ms: {(t1 - t0) * 1000:.6f}")
    print("outputs:", [(x.shape, x.dtype) for x in out])

    print()
    print("=" * 80)
    print("[WARMUP]")
    print("=" * 80)
    warm = []
    for i in range(args.warmup):
        t0 = time.perf_counter()
        sess.run(None, feed)
        t1 = time.perf_counter()
        warm.append((t1 - t0) * 1000)
    print(
        f"warmup avg={np.mean(warm):.6f} ms "
        f"p50={percentile(warm, 50):.6f} "
        f"p95={percentile(warm, 95):.6f} "
        f"min={min(warm):.6f} max={max(warm):.6f}"
    )

    print()
    print("=" * 80)
    print("[BENCHMARK]")
    print("=" * 80)
    times = []
    for i in range(args.iters):
        t0 = time.perf_counter()
        sess.run(None, feed)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)

    print(
        f"benchmark avg={np.mean(times):.6f} ms "
        f"p50={percentile(times, 50):.6f} "
        f"p90={percentile(times, 90):.6f} "
        f"p95={percentile(times, 95):.6f} "
        f"p99={percentile(times, 99):.6f} "
        f"min={min(times):.6f} max={max(times):.6f} "
        f"std={np.std(times):.6f}"
    )

    profile_path = sess.end_profiling()
    print()
    print("=" * 80)
    print("[PROFILE SAVED]")
    print("=" * 80)
    print(profile_path)

    summarize_profile(profile_path)


if __name__ == "__main__":
    main()
