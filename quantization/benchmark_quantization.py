#!/usr/bin/env python3
import argparse
import json
import os
import statistics
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def peak_memory_mb():
     # 获取并返回测试过程中 GPU 的峰值显存占用（单位：MB）
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024 ** 2)
    return 0.0


def reset_peak_memory():
     # 清空 GPU 缓存并重置峰值显存统计，确保每次测试都在“干净”的环境下进行
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def load_model_and_tokenizer(model_path, precision):
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    device = get_device()

    if precision == "fp32":
        # 对于标准精度，通过 torch_dtype 参数指定
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float32,
            local_files_only=True,# 强制只从本地加载，避免联网
        )
        model = model.to(device)

    elif precision == "fp16":
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            local_files_only=True,
        )
        model = model.to(device)

    elif precision == "bf16":
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        )
        model = model.to(device)
    # 对于量化精度，需要使用 quantization_config 和 device_map
    #INT8 是业界的“黄金平衡点”。
    # 数学稳定性：INT8 拥有 256 个量化等级。研究表明，对于大多数神经网络，INT8 的精度损失非常小（通常小于 1%）。
    elif precision == "int8":
        quant_config = BitsAndBytesConfig(load_in_8bit=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=quant_config,
            device_map="auto",
            local_files_only=True,
        )
    #INT4 之所以必须搭配 FP16（或 BF16）计算，是因为 INT4 的“精度损失”太大了，大到如果连中间计算过程都用 INT4，模型就会变“傻”。
    elif precision == "int4":
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,# 启用 4-bit 加载
            bnb_4bit_compute_dtype=torch.float16, # 计算时用 FP16
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,  # 二次量化，进一步压缩模型
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=quant_config,
            device_map="auto",
            local_files_only=True,
        )

    else:
        raise ValueError(f"Unsupported precision: {precision}")

    model.eval()
    return model, tokenizer


@torch.no_grad()
def generate_once(model, tokenizer, prompt, max_new_tokens):
    device = get_device()
    inputs = tokenizer(prompt, return_tensors="pt")
    if hasattr(model, "device"):
        model_device = model.device
    else:
        model_device = torch.device(device)

    inputs = {k: v.to(model_device) for k, v in inputs.items()}

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()

    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    end = time.perf_counter()

    output_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    generated_tokens = outputs.shape[1] - inputs["input_ids"].shape[1]
    latency = end - start
    tps = generated_tokens / latency if latency > 0 else 0.0

    return {
        "latency_sec": latency,
        "generated_tokens": int(generated_tokens),
        "tokens_per_sec": tps,
        "output_text": output_text,
    }


def benchmark(model_path, precision, prompt, max_new_tokens, warmup_runs, test_runs):
    result = {
        "precision": precision,
        "model_path": model_path,
        "prompt": prompt,
        "max_new_tokens": max_new_tokens,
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

        # warmup
        for _ in range(warmup_runs):
            _ = generate_once(model, tokenizer, prompt, max_new_tokens)

        reset_peak_memory()

        latencies = []
        tps_list = []
        sample_output = None
        generated_tokens_list = []

        for i in range(test_runs):
            run = generate_once(model, tokenizer, prompt, max_new_tokens)
            latencies.append(run["latency_sec"])
            tps_list.append(run["tokens_per_sec"])
            generated_tokens_list.append(run["generated_tokens"])
            if sample_output is None:
                sample_output = run["output_text"]

        result.update({
            "avg_latency_sec": statistics.mean(latencies),
            "min_latency_sec": min(latencies),
            "max_latency_sec": max(latencies),
            "avg_tokens_per_sec": statistics.mean(tps_list),
            "avg_generated_tokens": statistics.mean(generated_tokens_list),
            "peak_memory_mb": peak_memory_mb(),
            "sample_output": sample_output,
        })

    except Exception as e:
        result["status"] = "error"
        result["error"] = str(e)

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="./hf_models/distilgpt2")
    parser.add_argument("--precision", type=str, required=True,
                        choices=["fp32", "fp16", "bf16", "int8", "int4"])
    parser.add_argument("--prompt", type=str,
                        default="Hello, I am testing low precision and quantized inference performance.")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--warmup-runs", type=int, default=3)
    parser.add_argument("--test-runs", type=int, default=10)
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    result = benchmark(
        model_path=args.model_path,
        precision=args.precision,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        warmup_runs=args.warmup_runs,
        test_runs=args.test_runs,
    )

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
