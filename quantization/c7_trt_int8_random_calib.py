import os
import time
import argparse
import numpy as np
import onnxruntime as ort

from onnxruntime.quantization import (
    quantize_static,
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    CalibrationMethod,
)


class RandomTokenCalibrationDataReader(CalibrationDataReader):
    def __init__(
        self,
        input_names,
        batch_size,
        seq_len,
        vocab_size,
        num_batches,
        seed=1234,
    ):
        self.input_names = input_names
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.num_batches = num_batches
        self.rng = np.random.default_rng(seed)
        self.count = 0

    def get_next(self):
        if self.count >= self.num_batches:
            return None

        self.count += 1

        feeds = {}

        for name in self.input_names:
            lname = name.lower()

            if "input_ids" in lname or lname == "input_ids":
                feeds[name] = self.rng.integers(
                    low=0,
                    high=self.vocab_size,
                    size=(self.batch_size, self.seq_len),
                    dtype=np.int64,
                )
            elif "attention_mask" in lname or lname == "attention_mask":
                feeds[name] = np.ones(
                    (self.batch_size, self.seq_len),
                    dtype=np.int64,
                )
            else:
                # Conservative fallback for integer-like model inputs.
                feeds[name] = np.ones(
                    (self.batch_size, self.seq_len),
                    dtype=np.int64,
                )

        return feeds


def get_session(model_path, providers, provider_options=None):
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.enable_profiling = False

    if provider_options is None:
        return ort.InferenceSession(model_path, sess_options=so, providers=providers)
    else:
        return ort.InferenceSession(
            model_path,
            sess_options=so,
            providers=providers,
            provider_options=provider_options,
        )


def make_random_inputs(session, batch_size, seq_len, vocab_size, seed=5678):
    rng = np.random.default_rng(seed)
    feeds = {}

    for inp in session.get_inputs():
        name = inp.name
        lname = name.lower()

        if "input_ids" in lname or lname == "input_ids":
            feeds[name] = rng.integers(
                0,
                vocab_size,
                size=(batch_size, seq_len),
                dtype=np.int64,
            )
        elif "attention_mask" in lname or lname == "attention_mask":
            feeds[name] = np.ones((batch_size, seq_len), dtype=np.int64)
        else:
            feeds[name] = np.ones((batch_size, seq_len), dtype=np.int64)

    return feeds


def softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def topk_indices(x, k):
    return np.argpartition(-x, kth=k - 1, axis=-1)[..., :k]


def topk_agreement(a, b, k):
    a_top = topk_indices(a, k)
    b_top = topk_indices(b, k)

    total = 0
    hit = 0

    flat_a = a_top.reshape(-1, k)
    flat_b = b_top.reshape(-1, k)

    for aa, bb in zip(flat_a, flat_b):
        hit += len(set(aa.tolist()) & set(bb.tolist()))
        total += k

    return hit / max(total, 1)


def topp_set(logits, p=0.9):
    probs = softmax(logits, axis=-1)
    sorted_idx = np.argsort(-probs, axis=-1)
    sorted_probs = np.take_along_axis(probs, sorted_idx, axis=-1)
    cumsum = np.cumsum(sorted_probs, axis=-1)
    mask = cumsum <= p

    # Always include first token.
    mask[..., 0] = True
    return sorted_idx, mask


def topp_agreement(a, b, p=0.9):
    a_idx, a_mask = topp_set(a, p)
    b_idx, b_mask = topp_set(b, p)

    flat_a_idx = a_idx.reshape(-1, a_idx.shape[-1])
    flat_b_idx = b_idx.reshape(-1, b_idx.shape[-1])
    flat_a_mask = a_mask.reshape(-1, a_mask.shape[-1])
    flat_b_mask = b_mask.reshape(-1, b_mask.shape[-1])

    scores = []

    for ai, am, bi, bm in zip(flat_a_idx, flat_a_mask, flat_b_idx, flat_b_mask):
        aset = set(ai[am].tolist())
        bset = set(bi[bm].tolist())
        union = aset | bset
        inter = aset & bset
        if len(union) == 0:
            scores.append(1.0)
        else:
            scores.append(len(inter) / len(union))

    return float(np.mean(scores))


def benchmark(session, feeds, warmup, repeat):
    for _ in range(warmup):
        session.run(None, feeds)

    t0 = time.perf_counter()
    for _ in range(repeat):
        session.run(None, feeds)
    t1 = time.perf_counter()

    return (t1 - t0) * 1000.0 / repeat


def correctness_eval(fp32_sess, int8_sess, batch_size, seq_len, vocab_size, cases):
    max_abs_list = []
    mean_abs_list = []
    rmse_list = []
    cosine_list = []
    top1_list = []
    top5_list = []
    top10_list = []
    topp90_list = []
    pseudo_nll_list = []

    for i in range(cases):
        feeds = make_random_inputs(
            fp32_sess,
            batch_size=batch_size,
            seq_len=seq_len,
            vocab_size=vocab_size,
            seed=10000 + i,
        )

        y0 = fp32_sess.run(None, feeds)[0]
        y1 = int8_sess.run(None, feeds)[0]

        # Supports [B, V] or [B, S, V]. If [B, S, V], use last token.
        if y0.ndim == 3:
            y0_last = y0[:, -1, :]
            y1_last = y1[:, -1, :]
        else:
            y0_last = y0
            y1_last = y1

        diff = y0_last - y1_last

        max_abs_list.append(float(np.max(np.abs(diff))))
        mean_abs_list.append(float(np.mean(np.abs(diff))))
        rmse_list.append(float(np.sqrt(np.mean(diff * diff))))

        a = y0_last.reshape(y0_last.shape[0], -1)
        b = y1_last.reshape(y1_last.shape[0], -1)

        cos = np.sum(a * b, axis=-1) / (
            np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-12
        )
        cosine_list.append(float(np.mean(cos)))

        top1_0 = np.argmax(y0_last, axis=-1)
        top1_1 = np.argmax(y1_last, axis=-1)
        top1_list.append(float(np.mean(top1_0 == top1_1)))

        top5_list.append(topk_agreement(y0_last, y1_last, 5))
        top10_list.append(topk_agreement(y0_last, y1_last, 10))
        topp90_list.append(topp_agreement(y0_last, y1_last, 0.90))

        # Synthetic pseudo-perplexity:
        # Use random next-token targets, because we are intentionally using random data.
        rng = np.random.default_rng(20000 + i)
        targets = rng.integers(
            low=0,
            high=y0_last.shape[-1],
            size=(y0_last.shape[0],),
            dtype=np.int64,
        )

        probs = softmax(y1_last, axis=-1)
        target_probs = probs[np.arange(y1_last.shape[0]), targets]
        nll = -np.log(target_probs + 1e-12)
        pseudo_nll_list.append(float(np.mean(nll)))

    pseudo_nll = float(np.mean(pseudo_nll_list))
    pseudo_ppl = float(np.exp(min(pseudo_nll, 20.0)))

    return {
        "max_abs_diff_mean": float(np.mean(max_abs_list)),
        "max_abs_diff_max": float(np.max(max_abs_list)),
        "mean_abs_diff_mean": float(np.mean(mean_abs_list)),
        "rmse_mean": float(np.mean(rmse_list)),
        "cosine_similarity_mean": float(np.mean(cosine_list)),
        "top1_agreement_mean": float(np.mean(top1_list)),
        "top5_overlap_mean": float(np.mean(top5_list)),
        "top10_overlap_mean": float(np.mean(top10_list)),
        "topp90_jaccard_mean": float(np.mean(topp90_list)),
        "synthetic_pseudo_nll_int8": pseudo_nll,
        "synthetic_pseudo_ppl_int8": pseudo_ppl,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fp32_model", required=True)
    parser.add_argument("--int8_qdq_model", required=True)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--seq_len", type=int, default=64)
    parser.add_argument("--vocab_size", type=int, default=50257)
    parser.add_argument("--calib_batches", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeat", type=int, default=100)
    parser.add_argument("--correctness_cases", type=int, default=10)
    parser.add_argument("--engine_cache_dir", default="./trt_engine_cache_int8")
    parser.add_argument("--summary", default="c7_trt_int8_random_summary.txt")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.int8_qdq_model), exist_ok=True)
    os.makedirs(args.engine_cache_dir, exist_ok=True)

    print("Available providers:", ort.get_available_providers())

    # Temporary CPU session to inspect inputs.
    inspect_sess = get_session(args.fp32_model, providers=["CPUExecutionProvider"])
    input_names = [i.name for i in inspect_sess.get_inputs()]

    print("Model inputs:")
    for i in inspect_sess.get_inputs():
        print(" ", i.name, i.shape, i.type)

    print("\n[1] Static QDQ INT8 quantization with RANDOM calibration data")
    print("FP32:", args.fp32_model)
    print("INT8 QDQ:", args.int8_qdq_model)

    calib_reader = RandomTokenCalibrationDataReader(
        input_names=input_names,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        vocab_size=args.vocab_size,
        num_batches=args.calib_batches,
    )

    quantize_static(
        model_input=args.fp32_model,
        model_output=args.int8_qdq_model,
        calibration_data_reader=calib_reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
        per_channel=True,
        reduce_range=False,
        op_types_to_quantize=["MatMul", "Gemm"],
    )

    fp32_size = os.path.getsize(args.fp32_model) / 1024 / 1024
    int8_size = os.path.getsize(args.int8_qdq_model) / 1024 / 1024

    print(f"FP32 size: {fp32_size:.3f} MB")
    print(f"INT8 QDQ size: {int8_size:.3f} MB")

    print("\n[2] Create FP32 CUDA session")
    fp32_sess = get_session(
        args.fp32_model,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )

    print("\n[3] Create INT8 TensorRT session")
    trt_options = {
        "trt_fp16_enable": True,
        "trt_int8_enable": True,
        "trt_engine_cache_enable": True,
        "trt_engine_cache_path": args.engine_cache_dir,
        "trt_timing_cache_enable": True,
        "trt_builder_optimization_level": 5,
    }

    int8_sess = get_session(
        args.int8_qdq_model,
        providers=["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
        provider_options=[trt_options, {}, {}],
    )

    print("FP32 providers:", fp32_sess.get_providers())
    print("INT8 providers:", int8_sess.get_providers())

    feeds = make_random_inputs(
        fp32_sess,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        vocab_size=args.vocab_size,
        seed=999,
    )

    print("\n[4] Benchmark")
    fp32_lat = benchmark(fp32_sess, feeds, args.warmup, args.repeat)
    int8_lat = benchmark(int8_sess, feeds, args.warmup, args.repeat)

    speedup = fp32_lat / int8_lat if int8_lat > 0 else float("nan")
    reduction = (1.0 - int8_lat / fp32_lat) * 100.0 if fp32_lat > 0 else float("nan")

    print(f"FP32 CUDA latency: {fp32_lat:.6f} ms")
    print(f"INT8 TensorRT latency: {int8_lat:.6f} ms")
    print(f"Speedup: {speedup:.3f}x")
    print(f"Latency reduction: {reduction:.2f}%")

    print("\n[5] Correctness / consistency validation")
    metrics = correctness_eval(
        fp32_sess=fp32_sess,
        int8_sess=int8_sess,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        vocab_size=args.vocab_size,
        cases=args.correctness_cases,
    )

    for k, v in metrics.items():
        print(f"{k}: {v}")

    with open(args.summary, "w") as f:
        f.write("C7 TensorRT INT8 Random Calibration Summary")
        f.write("=" * 80 + "\n")
        f.write(f"FP32 model: {args.fp32_model}\n")
        f.write(f"INT8 QDQ model: {args.int8_qdq_model}\n")
        f.write(f"Batch size: {args.batch_size}\n")
        f.write(f"Sequence length: {args.seq_len}\n")
        f.write(f"Calibration data: RANDOM synthetic token IDs")
        f.write(f"Calibration batches: {args.calib_batches}\n")
        f.write(f"Engine cache dir: {args.engine_cache_dir}\n")

        f.write("[Model size]\n")
        f.write(f"FP32 model size: {fp32_size:.3f} MB")
        f.write(f"INT8 QDQ model size: {int8_size:.3f} M")
        f.write(f"Size reduction: {(1 - int8_size / fp32_size) * 100:.2f}%\n")

        f.write("[GPU benchmark]\n")
        f.write(f"FP32 CUDA latency: {fp32_lat:.6f} ms")
        f.write(f"INT8 TensorRT latency: {int8_lat:.6f} ms")
        f.write(f"Speedup: {speedup:.3f}x")
        f.write(f"Latency reduction: {reduction:.2f}%\n")

        f.write("[Correctness and consistency]\n")
        for k, v in metrics.items():
            f.write(f"{k}: {v}\n")

        f.write("\n[Important note]\n")
        f.write(
            "This TensorRT INT8 experiment uses random synthetic calibration data. "
            "It demonstrates the INT8 deployment workflow and engine construction path, "
            "but it should not be interpreted as a representative production-quality "
            "INT8 calibration result for language-model deployment.\n"
        )

    print("\nSaved summary:", args.summary)


if __name__ == "__main__":
    main()
