#!/usr/bin/env python3
import argparse
import json
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
#增强版，包含优化
#支持的优化方向
#--graph-opt-level disable|basic|extended|all
#--provider cpu|cuda|tensorrt
#--batch-size
#--seq-len
#--use-io-binding

#加载 ONNX model
#用 ONNX Runtime 做 forward benchmark
#同时加载 PyTorch model 做输出对齐



# export_onnx_forward.py 改成只输出 last-token logits

# full logits: [B, S, vocab]
# last logits: [B, vocab]
# benchmark_onnx_forward.py 增加真实服务器延迟模式

# 分配 GPU input/output buffer：计时器外
# 每轮 CPU→GPU input copy：可选计入
# ONNX Runtime GPU compute：计入
# GPU→CPU output copy：可选计入
# 这样你后面可以同时测三种东西：

# text
# compute-only:
#   input copy 不计，output copy 不计

# compute + output copy:
#   input copy 不计，output copy 计

# server-realistic:
#   input copy 计，compute 计，output copy 计
# 你的原始代码现在是：

# text
# OrtValue.ortvalue_from_numpy(input_ids, "cuda", 0)
# 这一步已经把 numpy 输入拷到了 GPU，但发生在计时器外。所以它不是 server-realistic latency。


class CausalLMWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.logits


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--onnx-path", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)

    parser.add_argument("--precision", type=str, choices=["fp32", "fp16"], default="fp32")
    parser.add_argument("--prompt", type=str, default="Hello, I am testing ONNX Runtime inference.")

    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=32)

    parser.add_argument("--warmup-runs", type=int, default=5)
    parser.add_argument("--test-runs", type=int, default=20)

    parser.add_argument(
        "--provider",
        type=str,
        choices=["cpu", "cuda", "tensorrt"],
        default="cuda",
        help="Execution provider to use for ONNX Runtime.",
    )

    parser.add_argument(
        "--graph-opt-level",
        type=str,
        choices=["disable", "basic", "extended", "all"],
        default="all",
        help="ONNX Runtime graph optimization level.",
    )

    parser.add_argument(
        "--use-io-binding",
        action="store_true",
        help="Use ONNX Runtime I/O binding. Mainly useful for CUDA/TensorRT providers.",
    )

    parser.add_argument(
        "--include-output-copy-in-latency",
        action="store_true",
        help=(
            "When using I/O binding, copy output back to CPU inside the timed region. "
            "If disabled, benchmark focuses more on device-side execution latency."
        ),
    )

    parser.add_argument(
        "--disable-torch-reference",
        action="store_true",
        help="Skip PyTorch reference comparison and only benchmark ONNX Runtime.",
    )

    return parser.parse_args()


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_torch_dtype(precision: str):
    if precision == "fp16":
        return torch.float16
    if precision == "fp32":
        return torch.float32
    raise ValueError(f"Unsupported precision: {precision}")


def get_graph_optimization_level(level: str):
    mapping = {
        "disable": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
        "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
        "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
        "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
    }
    return mapping[level]


def get_provider_list(provider: str):
    available = ort.get_available_providers()

    if provider == "cpu":
        return ["CPUExecutionProvider"]

    if provider == "cuda":
        if "CUDAExecutionProvider" not in available:
            raise RuntimeError(
                f"CUDAExecutionProvider is not available. Available providers: {available}"
            )
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]

    if provider == "tensorrt":
        if "TensorrtExecutionProvider" not in available:
            raise RuntimeError(
                f"TensorrtExecutionProvider is not available. Available providers: {available}"
            )
        if "CUDAExecutionProvider" not in available:
            raise RuntimeError(
                f"CUDAExecutionProvider is required as fallback for TensorRT. "
                f"Available providers: {available}"
            )
        return ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]

    raise ValueError(f"Unsupported provider: {provider}")


def prepare_inputs(tokenizer, prompt: str, batch_size: int, seq_len: int):
    prompts = [prompt for _ in range(batch_size)]

    encoded = tokenizer(
        prompts,
        return_tensors="np",
        padding="max_length",
        truncation=True,
        max_length=seq_len,
    )

    input_ids = encoded["input_ids"].astype(np.int64)
    attention_mask = encoded["attention_mask"].astype(np.int64)

    return input_ids, attention_mask


def create_ort_session(args):
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = get_graph_optimization_level(args.graph_opt_level)

    providers = get_provider_list(args.provider)

    session = ort.InferenceSession(
        args.onnx_path,
        sess_options=sess_options,
        providers=providers,
    )

    return session


def load_torch_model(args, device: str):
    torch_dtype = get_torch_dtype(args.precision)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch_dtype,
        local_files_only=True,
    )

    model.config.use_cache = False
    if hasattr(model.config, "_attn_implementation"):
        model.config._attn_implementation = "eager"

    model.eval()
    model.to(device)

    wrapped_model = CausalLMWrapper(model).to(device)
    wrapped_model.eval()

    return tokenizer, wrapped_model


def benchmark_ort_sess_run(
    session,
    input_ids: np.ndarray,
    attention_mask: np.ndarray,
    warmup_runs: int,
    test_runs: int,
):
    ort_inputs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
    }

    for _ in range(warmup_runs):
        _ = session.run(None, ort_inputs)

    latencies = []
    last_outputs = None

    for _ in range(test_runs):
        start = time.perf_counter()
        last_outputs = session.run(None, ort_inputs)
        end = time.perf_counter()
        latencies.append(end - start)

    return latencies, last_outputs[0]


def benchmark_ort_io_binding(
    session,
    input_ids: np.ndarray,
    attention_mask: np.ndarray,
    warmup_runs: int,
    test_runs: int,
    include_output_copy_in_latency: bool,
):
    if "CUDAExecutionProvider" not in session.get_providers() and "TensorrtExecutionProvider" not in session.get_providers():
        raise RuntimeError("I/O binding is intended for CUDA/TensorRT providers.")

    io_binding = session.io_binding()

    input_ids_ort = ort.OrtValue.ortvalue_from_numpy(input_ids, "cuda", 0)
#这就是“贴标签”。
#你告诉 ORT：“嘿，模型里那个叫 input_ids 的输入节点，不要去显存里瞎找了，直接连到 input_ids_ort 这个对象对应的显存地址上去。”
    
    attention_mask_ort = ort.OrtValue.ortvalue_from_numpy(attention_mask, "cuda", 0)

    io_binding.bind_ortvalue_input("input_ids", input_ids_ort)
    io_binding.bind_ortvalue_input("attention_mask", attention_mask_ort)

    # Let ONNX Runtime allocate output on CUDA.
    io_binding.bind_output("logits", "cuda")

    for _ in range(warmup_runs):
        session.run_with_iobinding(io_binding)
        if include_output_copy_in_latency:
            _ = io_binding.copy_outputs_to_cpu()

    latencies = []
    last_output = None

    for _ in range(test_runs):
        start = time.perf_counter()
        session.run_with_iobinding(io_binding)
        if include_output_copy_in_latency:
            outputs = io_binding.copy_outputs_to_cpu()
            last_output = outputs[0]
        end = time.perf_counter()
        latencies.append(end - start)

    # If output copy was not included in the timed region, copy once after benchmark
    # for correctness comparison.
    if last_output is None:
        outputs = io_binding.copy_outputs_to_cpu()
        last_output = outputs[0]

    return latencies, last_output


def run_torch_reference(
    model,
    input_ids_np: np.ndarray,
    attention_mask_np: np.ndarray,
    device: str,
):
    input_ids = torch.from_numpy(input_ids_np).to(device)
    attention_mask = torch.from_numpy(attention_mask_np).to(device)

    with torch.no_grad():
        if device == "cuda":
            torch.cuda.synchronize()
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        if device == "cuda":
            torch.cuda.synchronize()

    return outputs.detach().float().cpu().numpy()


def compare_outputs(torch_logits: np.ndarray, onnx_logits: np.ndarray):
    torch_logits = torch_logits.astype(np.float32)
    onnx_logits = onnx_logits.astype(np.float32)

    abs_diff = np.abs(torch_logits - onnx_logits)

    allclose = np.allclose(
        torch_logits,
        onnx_logits,
        rtol=1e-2,
        atol=1e-1,
    )

    # sample from batch 0, last token, first 10 vocab logits
    torch_sample = torch_logits[0, -1, :10].tolist()
    onnx_sample = onnx_logits[0, -1, :10].tolist()

    return {
        "torch_shape": list(torch_logits.shape),
        "onnx_shape": list(onnx_logits.shape),
        "max_abs_diff": float(abs_diff.max()),
        "mean_abs_diff": float(abs_diff.mean()),
        "allclose": bool(allclose),
        "torch_last_token_logits_sample": torch_sample,
        "onnx_last_token_logits_sample": onnx_sample,
    }


def summarize_latency(latencies: List[float], batch_size: int):
    avg_latency = float(np.mean(latencies))
    min_latency = float(np.min(latencies))
    max_latency = float(np.max(latencies))

    throughput_samples_per_sec = float(batch_size / avg_latency)

    return {
        "avg_latency_sec": avg_latency,
        "min_latency_sec": min_latency,
        "max_latency_sec": max_latency,
        "avg_latency_ms": avg_latency * 1000.0,
        "min_latency_ms": min_latency * 1000.0,
        "max_latency_ms": max_latency * 1000.0,
        "throughput_samples_per_sec": throughput_samples_per_sec,
    }


def main():
    args = parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    available_providers = ort.get_available_providers()

    device = get_device()

    if args.precision == "fp16" and device != "cuda":
        raise RuntimeError("PyTorch fp16 reference requires CUDA in this script.")

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    input_ids, attention_mask = prepare_inputs(
        tokenizer=tokenizer,
        prompt=args.prompt,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
    )

    session = create_ort_session(args)

    if args.use_io_binding:
        latencies, onnx_logits = benchmark_ort_io_binding(
            session=session,
            input_ids=input_ids,
            attention_mask=attention_mask,
            warmup_runs=args.warmup_runs,
            test_runs=args.test_runs,
            include_output_copy_in_latency=args.include_output_copy_in_latency,
        )
    else:
        latencies, onnx_logits = benchmark_ort_sess_run(
            session=session,
            input_ids=input_ids,
            attention_mask=attention_mask,
            warmup_runs=args.warmup_runs,
            test_runs=args.test_runs,
        )

    latency_summary = summarize_latency(latencies, args.batch_size)

    comparison = None
    if not args.disable_torch_reference:
        _, torch_model = load_torch_model(args, device)
        torch_logits = run_torch_reference(
            model=torch_model,
            input_ids_np=input_ids,
            attention_mask_np=attention_mask,
            device=device,
        )
        comparison = compare_outputs(torch_logits, onnx_logits)

    result = {
        "framework": "onnxruntime",
        "model_path": args.model_path,
        "onnx_path": args.onnx_path,
        "precision_for_torch_reference": args.precision,
        "prompt": args.prompt,
        "batch_size": args.batch_size,
        "seq_len": args.seq_len,
        "warmup_runs": args.warmup_runs,
        "test_runs": args.test_runs,
        "torch_version": torch.__version__,
        "onnxruntime_version": ort.__version__,
        "cuda_available": torch.cuda.is_available(),
        "status": "ok",
        "available_providers": available_providers,
        "requested_provider": args.provider,
        "session_providers": session.get_providers(),
        "graph_opt_level": args.graph_opt_level,
        "use_io_binding": args.use_io_binding,
        "include_output_copy_in_latency": args.include_output_copy_in_latency,
        **latency_summary,
        "comparison": comparison,
    }

    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
