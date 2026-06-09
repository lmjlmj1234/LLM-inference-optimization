#!/usr/bin/env python3
import argparse
import json
import os
import statistics
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 用途：

# 用 PyTorch 跑 forward()
# 测 latency
# 保存 logits 统计信息
# 输出 json
# 注意：

# 这里不是 generate()
# 是单次前向 model(**inputs).logits
def get_device():
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def peak_memory_mb():
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024 ** 2)
    return 0.0


def reset_peak_memory():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def load_model_and_tokenizer(model_path, precision):
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    device = get_device()

    if precision == "fp32":
        torch_dtype = torch.float32
    elif precision == "fp16":
        torch_dtype = torch.float16
    elif precision == "bf16":
        torch_dtype = torch.bfloat16
    else:
        raise ValueError(f"Unsupported precision for torch forward benchmark: {precision}")

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch_dtype,
        local_files_only=True,
    )
    model = model.to(device)
    model.eval()

    return model, tokenizer


@torch.no_grad()
#model.generate()：像是在写作文。模型要思考几十次，写一个字，再想下一个字。
#model(**inputs)：像是在做填空题。你给它一句话，它只算一次，告诉你“下一个字可能是什么”。
def forward_once(model, tokenizer, prompt):
    inputs = tokenizer(prompt, return_tensors="pt")

    if hasattr(model, "device"):
        model_device = model.device
    else:
        model_device = torch.device(get_device())

    inputs = {k: v.to(model_device) for k, v in inputs.items()}

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    # ... 模型计算 ...
    outputs = model(**inputs)
    logits = outputs.logits

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    # ... 模型计算 ...
    end = time.perf_counter()

    last_token_logits = logits[:, -1, :].float().cpu()

    return {
        "latency_sec": end - start,
        "logits_shape": list(logits.shape),
        "last_token_logits": last_token_logits,
    }


def benchmark(model_path, precision, prompt, warmup_runs, test_runs):
    result = {
        "framework": "pytorch",
        "precision": precision,
        "model_path": model_path,
        "prompt": prompt,
        "warmup_runs": warmup_runs,
        "test_runs": test_runs,
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "status": "ok",
    }

    try:
        reset_peak_memory()
        model, tokenizer = load_model_and_tokenizer(model_path, precision)

        for _ in range(warmup_runs):
            _ = forward_once(model, tokenizer, prompt)

        reset_peak_memory()

        latencies = []
        sample_logits_shape = None
        sample_last_token_logits = None

        for _ in range(test_runs):
            run = forward_once(model, tokenizer, prompt)
            latencies.append(run["latency_sec"])
            if sample_logits_shape is None:
                sample_logits_shape = run["logits_shape"]
            if sample_last_token_logits is None:
                sample_last_token_logits = run["last_token_logits"]

        result.update({
            "avg_latency_sec": statistics.mean(latencies),
            "min_latency_sec": min(latencies),
            "max_latency_sec": max(latencies),
            "peak_memory_mb": peak_memory_mb(),
            "logits_shape": sample_logits_shape,
            "last_token_logits_sample": sample_last_token_logits[0, :10].tolist(),
        })

    except Exception as e:
        result["status"] = "error"
        result["error"] = str(e)

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="./hf_models/distilgpt2")
    parser.add_argument("--precision", type=str, required=True, choices=["fp32", "fp16", "bf16"])
    parser.add_argument("--prompt", type=str,
                        default="Hello, I am testing forward inference performance.")
    parser.add_argument("--warmup-runs", type=int, default=3)
    parser.add_argument("--test-runs", type=int, default=10)
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    result = benchmark(
        model_path=args.model_path,
        precision=args.precision,
        prompt=args.prompt,
        warmup_runs=args.warmup_runs,
        test_runs=args.test_runs,
    )

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
