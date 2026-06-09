import argparse
import csv
import os
import platform
import subprocess
import time
from datetime import datetime

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

#运行系统命令
def run_cmd(cmd):
    try:
        return subprocess.check_output(cmd, shell=True, text=True, stderr=subprocess.STDOUT).strip()
    except Exception as e:
        return f"ERROR: {e}"

#检查GPU内存
def get_gpu_memory_mb():
    if not torch.cuda.is_available():
        return 0.0, 0.0
    allocated = torch.cuda.memory_allocated() / 1024 / 1024
    reserved = torch.cuda.memory_reserved() / 1024 / 1024
    return allocated, reserved

#环境检查函数：系统版本/python版本等
def write_environment(output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True) if os.path.dirname(output_path) else None

    lines = []
    lines.append("# Environment Report")
    lines.append(f"- Time: {datetime.now()}\n")
    lines.append(f"- Platform: {platform.platform()}\n")
    lines.append(f"- Python: {platform.python_version()}\n")
    lines.append(f"- PyTorch: {torch.__version__}\n")
    lines.append(f"- torch.version.cuda: {torch.version.cuda}\n")
    lines.append(f"- CUDA available: {torch.cuda.is_available()}\n")

    if torch.cuda.is_available():
        lines.append(f"- GPU count: {torch.cuda.device_count()}\n")
        lines.append(f"- GPU name: {torch.cuda.get_device_name(0)}\n")
        props = torch.cuda.get_device_properties(0)
        lines.append(f"- GPU total memory: {props.total_memory / 1024**3:.2f} GB")
        lines.append(f"- Compute capability: {props.major}.{props.minor}\n")
        lines.append(f"- cuDNN available: {torch.backends.cudnn.is_available()}\n")
        lines.append(f"- cuDNN version: {torch.backends.cudnn.version()}\n")

    lines.append("\n## System Commands")
    lines.append("### nvcc --version")
    lines.append("```text" + run_cmd("nvcc --version") + "\n```\n")
    lines.append("### nvidia-smi")
    lines.append("```text" + run_cmd("nvidia-smi") + "\n```\n")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

#同步GPU，确保GPU完成所有任务后再继续
def synchronize():
    if torch.cuda.is_available():
        torch.cuda.synchronize()

#性能测试函数
def benchmark_generate(
    model,
    tokenizer,
    prompt,
    device,
    dtype_name,
    batch_size,
    max_new_tokens,
    warmup,
    repeat,
):
    prompts = [prompt for _ in range(batch_size)]

    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
    )

    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)

    prompt_tokens = input_ids.shape[1]
    total_input_tokens = input_ids.numel()

    # warmup
    for _ in range(warmup):
        with torch.no_grad():
            _ = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
            )
        synchronize()

    latencies = []
    ttfts = []
    tpots = []
    tokens_per_s_list = []
    peak_allocated_list = []
    peak_reserved_list = []

    for _ in range(repeat):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        synchronize()
        t0 = time.perf_counter()

        # TTFT approximation:
        # generate 1 token first, then generate full output separately.
        # This is not perfect serving-level TTFT, but useful as baseline.
        with torch.no_grad():
            _ = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=1,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
            )
        synchronize()
        t_first = time.perf_counter()
        ttft = t_first - t0

        synchronize()
        t1 = time.perf_counter()
        with torch.no_grad():
            outputs = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
            )
        synchronize()
        t2 = time.perf_counter()

        latency = t2 - t1
        generated_tokens = outputs.shape[1] - input_ids.shape[1]
        total_generated_tokens = generated_tokens * batch_size

        tokens_per_s = total_generated_tokens / latency if latency > 0 else 0.0
        tpot = latency / total_generated_tokens if total_generated_tokens > 0 else 0.0

        peak_allocated = torch.cuda.max_memory_allocated() / 1024 / 1024 if torch.cuda.is_available() else 0.0
        peak_reserved = torch.cuda.max_memory_reserved() / 1024 / 1024 if torch.cuda.is_available() else 0.0

        latencies.append(latency)
        ttfts.append(ttft)
        tpots.append(tpot)
        tokens_per_s_list.append(tokens_per_s)
        peak_allocated_list.append(peak_allocated)
        peak_reserved_list.append(peak_reserved)
    #计算平均值并返回
    def avg(x):
        return sum(x) / len(x)

    return {
        "dtype": dtype_name,
        "batch_size": batch_size,
        "prompt_tokens": prompt_tokens,
        "input_tokens_total": total_input_tokens,
        "max_new_tokens": max_new_tokens,
        "latency_s": avg(latencies),
        "tokens_per_s": avg(tokens_per_s_list),
        "ttft_s": avg(ttfts),
        "tpot_s_per_token": avg(tpots),
        "peak_mem_allocated_mb": avg(peak_allocated_list),
        "peak_mem_reserved_mb": avg(peak_reserved_list),
    }

#模型加载
def load_model(model_name, device, dtype_name):
    if dtype_name == "fp32":
        dtype = torch.float32
    elif dtype_name == "fp16":
        dtype = torch.float16
    elif dtype_name == "bf16":
        dtype = torch.bfloat16
    else:
        raise ValueError(f"Unsupported dtype: {dtype_name}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)#从网上下载预训练好的模型

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )

    model.to(device)
    model.eval()

    return model, tokenizer

#结果输出函数
def write_csv(results, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    fieldnames = list(results[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow(row)

#写入Markdown报告（可以用浏览器打开）：解释每个指标的含义，创建一个表格，展示所有测试结果，提供分析模板（5个问题，引导后续分析）
def write_markdown_report(results, path, model_name, device):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    lines = []
    lines.append("# C1 PyTorch CUDA Baseline Benchmark Report")
    lines.append(f"- Model: `{model_name}`\n")
    lines.append(f"- Device: `{device}`\n")
    lines.append(f"- Time: {datetime.now()}\n")
    lines.append("\n## Metrics Explanation")
    lines.append("- latency_s: time to generate max_new_tokens for the whole batch")
    lines.append("- tokens_per_s: generated tokens per second")
    lines.append("- TTFT: approximate time to first token")
    lines.append("- TPOT: time per output token")
    lines.append("- peak_mem_allocated_mb: PyTorch peak allocated GPU memory")
    lines.append("- peak_mem_reserved_mb: PyTorch peak reserved GPU memory")

    headers = [
        "dtype",
        "batch",
        "prompt_tokens",
        "new_tokens",
        "latency_s",
        "tokens/s",
        "TTFT_s",
        "TPOT_ms",
        "peak_alloc_MB",
        "peak_reserved_MB",
    ]

    lines.append("\n## Results")
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")

    for r in results:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(r["dtype"]),
                    str(r["batch_size"]),
                    str(r["prompt_tokens"]),
                    str(r["max_new_tokens"]),
                    f"{r['latency_s']:.4f}",
                    f"{r['tokens_per_s']:.2f}",
                    f"{r['ttft_s']:.4f}",
                    f"{r['tpot_s_per_token'] * 1000:.2f}",
                    f"{r['peak_mem_allocated_mb']:.1f}",
                    f"{r['peak_mem_reserved_mb']:.1f}",
                ]
            )
            + " |"
        )

    lines.append("\n## Initial Analysis Template")
    lines.append("1. How does batch size affect tokens/s and latency?\n")
    lines.append("2. How does prompt length affect TTFT?\n")
    lines.append("3. Does FP16 reduce memory and improve throughput compared with FP32?\n")
    lines.append("4. Is the workload more memory-bound or compute-bound during decode?\n")
    lines.append("5. What should be optimized in C2/C3: KV cache, batching, attention, or dtype?\n")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    #设置参数
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="distilgpt2")
    parser.add_argument("--dtype", type=str, default="fp16", choices=["fp32", "fp16", "bf16"])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument(
        "--prompt",
        type=str,
        default="Explain the difference between prefill and decode in transformer inference.",
    )
    parser.add_argument("--out-dir", type=str, default="benchmarks/results")
    args = parser.parse_args()
    #检查GPU
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Please check your PyTorch CUDA installation.")

    device = "cuda"
    #创建输出目录
    os.makedirs(args.out_dir, exist_ok=True)
    #写环境报告
    write_environment("environment.md")
    #加载模型
    print(f"Loading model: {args.model}, dtype={args.dtype}")
    model, tokenizer = load_model(args.model, device, args.dtype)

    results = []
    #循环测试不同批量大小
    for bs in args.batch_sizes:
        print(f"Running benchmark: batch_size={bs}")
        try:
            result = benchmark_generate(
                model=model,
                tokenizer=tokenizer,
                prompt=args.prompt,
                device=device,
                dtype_name=args.dtype,
                batch_size=bs,
                max_new_tokens=args.max_new_tokens,
                warmup=args.warmup,
                repeat=args.repeat,
            )
            print(result)
            results.append(result)
        except torch.cuda.OutOfMemoryError:
            print(f"OOM at batch_size={bs}. Skipping.")
            torch.cuda.empty_cache()
    #保存结果：写入CSV文件/写入Markdown报告/打印保存路径
    csv_path = os.path.join(args.out_dir, "pytorch_cuda_baseline.csv")
    md_path = "benchmarks/benchmark_report.md"

    if results:
        write_csv(results, csv_path)
        write_markdown_report(results, md_path, args.model, device)
        print(f"CSV saved to: {csv_path}")
        print(f"Markdown report saved to: {md_path}")
    else:
        print("No successful benchmark results.")


if __name__ == "__main__":
    main()
