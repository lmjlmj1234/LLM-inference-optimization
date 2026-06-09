#!/usr/bin/env python3
import argparse
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import onnx
import onnxruntime as ort
from transformers import AutoTokenizer, AutoModelForCausalLM


def get_torch_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def export_to_onnx(model_path, onnx_path, max_length=64):
    """
    Export a Hugging Face causal LM to ONNX.
    This export uses a fixed input shape for simplicity/stability.
    """
    device = get_torch_device()

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        local_files_only=True,
    )
    model.eval().to(device)

    dummy_text = "Hello, I am testing ONNX Runtime inference."
    inputs = tokenizer(dummy_text, return_tensors="pt", padding="max_length",
                       truncation=True, max_length=max_length)

    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)

    # Export only logits forward, not full generate() loop.
    torch.onnx.export(
        model,
        (input_ids, attention_mask),
        onnx_path,
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "seq_len"},
            "attention_mask": {0: "batch_size", 1: "seq_len"},
            "logits": {0: "batch_size", 1: "seq_len"},
        },
        opset_version=17,
        do_constant_folding=True,
    )


def validate_onnx_model(onnx_path):
    model = onnx.load(onnx_path)
    onnx.checker.check_model(model)
    return True


def create_ort_session(onnx_path, use_cuda=True):
    available = ort.get_available_providers()

    if use_cuda and "CUDAExecutionProvider" in available:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]

    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    session = ort.InferenceSession(
        onnx_path,
        sess_options=sess_options,
        providers=providers,
    )
    return session


def run_pytorch_forward(model_path, prompt, max_length=64):
    device = get_torch_device()

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=dtype,
        local_files_only=True,
    ).eval().to(device)

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=max_length
    )
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)

    with torch.no_grad():
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        end = time.perf_counter()

    logits = outputs.logits.detach().float().cpu().numpy()
    return logits, end - start


def run_onnx_forward(session, tokenizer, prompt, max_length=64):
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=max_length
    )

    ort_inputs = {
        "input_ids": inputs["input_ids"].cpu().numpy().astype(np.int64),
        "attention_mask": inputs["attention_mask"].cpu().numpy().astype(np.int64),
    }

    start = time.perf_counter()
    ort_outputs = session.run(["logits"], ort_inputs)
    end = time.perf_counter()

    logits = ort_outputs[0]
    return logits, end - start


def compare_outputs(torch_logits, ort_logits):
    diff = np.abs(torch_logits - ort_logits)
    return {
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "allclose_atol_1e-2": bool(np.allclose(torch_logits, ort_logits, atol=1e-2)),
        "allclose_atol_1e-1": bool(np.allclose(torch_logits, ort_logits, atol=1e-1)),
    }


def benchmark_onnxruntime(model_path, onnx_path, prompt, warmup_runs, test_runs, max_length=64, force_export=False):
    result = {
        "model_path": model_path,
        "onnx_path": onnx_path,
        "prompt": prompt,
        "warmup_runs": warmup_runs,
        "test_runs": test_runs,
        "max_length": max_length,
        "torch_version": torch.__version__,
        "onnxruntime_version": ort.__version__,
        "cuda_available": torch.cuda.is_available(),
        "available_providers": ort.get_available_providers(),
        "status": "ok",
    }

    try:
        os.makedirs(os.path.dirname(onnx_path), exist_ok=True)

        if force_export or not os.path.exists(onnx_path):
            export_to_onnx(model_path, onnx_path, max_length=max_length)

        validate_onnx_model(onnx_path)

        session = create_ort_session(onnx_path, use_cuda=True)
        result["session_providers"] = session.get_providers()

        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # correctness check
        torch_logits, torch_latency = run_pytorch_forward(model_path, prompt, max_length=max_length)
        ort_logits, ort_latency = run_onnx_forward(session, tokenizer, prompt, max_length=max_length)
        cmp_result = compare_outputs(torch_logits, ort_logits)

        result["single_run_pytorch_latency_sec"] = torch_latency
        result["single_run_onnx_latency_sec"] = ort_latency
        result["correctness"] = cmp_result

        # warmup
        for _ in range(warmup_runs):
            _ = run_onnx_forward(session, tokenizer, prompt, max_length=max_length)

        latencies = []
        for _ in range(test_runs):
            _, lat = run_onnx_forward(session, tokenizer, prompt, max_length=max_length)
            latencies.append(lat)

        result.update({
            "avg_latency_sec": statistics.mean(latencies),
            "min_latency_sec": min(latencies),
            "max_latency_sec": max(latencies),
        })

    except Exception as e:
        result["status"] = "error"
        result["error"] = str(e)

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="./hf_models/distilgpt2")
    parser.add_argument("--onnx-path", type=str, default="./quantization/results/distilgpt2.onnx")
    parser.add_argument("--prompt", type=str,
                        default="Hello, I am testing low precision and quantized inference performance.")
    parser.add_argument("--warmup-runs", type=int, default=3)
    parser.add_argument("--test-runs", type=int, default=10)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--force-export", action="store_true")
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    result = benchmark_onnxruntime(
        model_path=args.model_path,
        onnx_path=args.onnx_path,
        prompt=args.prompt,
        warmup_runs=args.warmup_runs,
        test_runs=args.test_runs,
        max_length=args.max_length,
        force_export=args.force_export,
    )

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
