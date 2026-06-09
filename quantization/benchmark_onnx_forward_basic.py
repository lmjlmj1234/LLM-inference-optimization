#!/usr/bin/env python3
import argparse
import json
import os
import statistics
import time

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

#非增强版，接口少，只是用于实现，无任何优化
#加载 ONNX model
#用 ONNX Runtime 做 forward benchmark
#同时加载 PyTorch model 做输出对齐




def get_device():
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def create_session(onnx_path, cpu_only=False):
    available_providers = ort.get_available_providers()
    # 自动检测显卡
    if (not cpu_only) and ("CUDAExecutionProvider" in available_providers):
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]

    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL#全开优化：ORT_ENABLE_ALL 是告诉 ONNX Runtime：“别客气，把所有能做的图优化（比如算子融合）都给我开了！”

    session = ort.InferenceSession(
        onnx_path,
        sess_options=sess_options,
        providers=providers,
    )
    return session, available_providers


def load_tokenizer(model_path):
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_torch_model(model_path, precision):
    device = get_device()

    if precision == "fp32":
        torch_dtype = torch.float32
    elif precision == "fp16":
        torch_dtype = torch.float16
    elif precision == "bf16":
        torch_dtype = torch.bfloat16
    else:
        raise ValueError(f"Unsupported precision for torch comparison: {precision}")

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch_dtype,
        local_files_only=True,
    )
    model = model.to(device)
    model.eval()
    return model


def prepare_inputs(tokenizer, prompt):
    # PyTorch 用 Tensor，ONNX 用 Numpy
    encoded_pt = tokenizer(prompt, return_tensors="pt")
    encoded_np = tokenizer(prompt, return_tensors="np")

    return encoded_pt, encoded_np


@torch.no_grad()
def run_torch_forward(model, encoded_pt):
    if hasattr(model, "device"):
        model_device = model.device
    else:
        model_device = torch.device(get_device())

    inputs = {k: v.to(model_device) for k, v in encoded_pt.items()}
    outputs = model(**inputs)
    logits = outputs.logits.float().cpu().numpy()
    return logits


def run_onnx_forward(session, encoded_np):
    ort_inputs = {
        "input_ids": encoded_np["input_ids"].astype(np.int64),
        "attention_mask": encoded_np["attention_mask"].astype(np.int64),
    }
    outputs = session.run(["logits"], ort_inputs)
    logits = outputs[0]
    return logits


def benchmark_onnx(session, encoded_np, warmup_runs, test_runs):
    ort_inputs = {
        "input_ids": encoded_np["input_ids"].astype(np.int64),
        "attention_mask": encoded_np["attention_mask"].astype(np.int64),
    }
    # 1. 预热：先跑几次，把显卡“热”起来
    for _ in range(warmup_runs):
        _ = session.run(["logits"], ort_inputs)

    latencies = []
    sample_logits = None
    # 2. 正式测试：计时
    for _ in range(test_runs):
        start = time.perf_counter()#time.perf_counter()，这是 Python 里精度最高的计时器。
        outputs = session.run(["logits"], ort_inputs)
        end = time.perf_counter()

        latencies.append(end - start)
        if sample_logits is None:
            sample_logits = outputs[0]

    return {
        "avg_latency_sec": statistics.mean(latencies),
        "min_latency_sec": min(latencies),
        "max_latency_sec": max(latencies),
        "sample_logits": sample_logits,
    }



#为什么要做这个？
#有时候 ONNX 导出会出问题（比如精度损失），导致模型变“傻”。比如 PyTorch 算出“你好”的概率是 0.9，ONNX 算出是 0.1，这就完蛋了。
def compare_outputs(torch_logits, onnx_logits, atol=1e-3, rtol=1e-3):
    diff = np.abs(torch_logits - onnx_logits)
    max_abs_diff = float(np.max(diff))
    mean_abs_diff = float(np.mean(diff))
    allclose = bool(np.allclose(torch_logits, onnx_logits, atol=atol, rtol=rtol))
    #这是一个数学函数，用来判断两个矩阵是否“足够接近”。因为计算机浮点数计算有误差，不可能完全相等，所以只要误差在 0.001 (1e-3) 以内，我们就认为它们是一样的。
    return {
        "torch_shape": list(torch_logits.shape),
        "onnx_shape": list(onnx_logits.shape),
        "max_abs_diff": max_abs_diff,
        "mean_abs_diff": mean_abs_diff,
        "allclose": allclose,
        "torch_last_token_logits_sample": torch_logits[0, -1, :10].tolist(),
        "onnx_last_token_logits_sample": onnx_logits[0, -1, :10].tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="./hf_models/distilgpt2")
    parser.add_argument("--onnx-path", type=str, required=True)
    parser.add_argument("--precision", type=str, default="fp32", choices=["fp32", "fp16", "bf16"])
    parser.add_argument("--prompt", type=str,
                        default="Hello, I am testing ONNX forward inference performance.")
    parser.add_argument("--warmup-runs", type=int, default=3)
    parser.add_argument("--test-runs", type=int, default=10)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    result = {
        "framework": "onnxruntime",
        "model_path": args.model_path,
        "onnx_path": args.onnx_path,
        "precision_for_torch_reference": args.precision,
        "prompt": args.prompt,
        "warmup_runs": args.warmup_runs,
        "test_runs": args.test_runs,
        "torch_version": torch.__version__,
        "onnxruntime_version": ort.__version__,
        "cuda_available": torch.cuda.is_available(),
        "status": "ok",
    }

    try:
        tokenizer = load_tokenizer(args.model_path)
        encoded_pt, encoded_np = prepare_inputs(tokenizer, args.prompt)

        session, available_providers = create_session(args.onnx_path, cpu_only=args.cpu_only)
        torch_model = load_torch_model(args.model_path, args.precision)

        torch_logits = run_torch_forward(torch_model, encoded_pt)
        onnx_bench = benchmark_onnx(session, encoded_np, args.warmup_runs, args.test_runs)
        onnx_logits = onnx_bench["sample_logits"]

        compare_result = compare_outputs(torch_logits, onnx_logits)

        result.update({
            "available_providers": available_providers,
            "session_providers": session.get_providers(),
            "avg_latency_sec": onnx_bench["avg_latency_sec"],
            "min_latency_sec": onnx_bench["min_latency_sec"],
            "max_latency_sec": onnx_bench["max_latency_sec"],
            "comparison": compare_result,
        })

    except Exception as e:
        result["status"] = "error"
        result["error"] = str(e)

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
