#!/usr/bin/env bash
set -e

mkdir -p quantization/results
mkdir -p quantization/logs

cat > quantization/benchmark_precision.py <<'PY'
import os
import json
import time
import argparse
import statistics
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_PATHS = [
    "./hf_models/distilgpt2",
    "/mnt/e/llm-amd-gpu-inference-optimization/hf_models/distilgpt2",
]

def find_model_path():
    for path in MODEL_PATHS:
        if os.path.exists(path):
            return path
    raise FileNotFoundError("No local model path found in MODEL_PATHS")

def get_dtype(dtype_str):
    dtype_str = dtype_str.lower()
    if dtype_str == "fp32":
        return torch.float32
    elif dtype_str == "fp16":
        return torch.float16
    elif dtype_str == "bf16":
        return torch.bfloat16
    else:
        raise ValueError(f"Unsupported dtype: {dtype_str}")

def device_supports_dtype(device, dtype):
    if device.type == "cpu":
        if dtype == torch.float16:
            return False, "FP16 on CPU is generally unsupported or not useful"
        return True, ""
    elif device.type == "cuda":
        if dtype == torch.bfloat16:
            if hasattr(torch.cuda, "is_bf16_supported"):
                ok = torch.cuda.is_bf16_supported()
                return ok, "BF16 not supported on this CUDA device" if not ok else ""
        return True, ""
    return False, f"Unsupported device type: {device.type}"

def load_model_and_tokenizer(model_path, dtype, device):
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if device.type == "cuda":
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            local_files_only=True,
            torch_dtype=dtype,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            local_files_only=True,
        )
        model = model.to(dtype=dtype)

    model.to(device)
    model.eval()
    return tokenizer, model

def benchmark_generation(
    model,
    tokenizer,
    device,
    prompt,
    max_new_tokens=32,
    warmup_runs=3,
    test_runs=10,
):
    inputs = tokenizer(prompt, return_tensors="pt", padding=False)
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)
    pad_token_id = tokenizer.eos_token_id

    gen_kwargs = dict(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=pad_token_id,
    )

    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model.generate(**gen_kwargs)

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    latencies = []
    outputs = None

    with torch.no_grad():
        for _ in range(test_runs):
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.time()

            outputs = model.generate(**gen_kwargs)

            if device.type == "cuda":
                torch.cuda.synchronize()
            end = time.time()
            latencies.append(end - start)

    output_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    new_tokens = outputs.shape[1] - input_ids.shape[1]

    avg_latency = statistics.mean(latencies)
    min_latency = min(latencies)
    max_latency = max(latencies)
    std_latency = statistics.pstdev(latencies) if len(latencies) > 1 else 0.0
    avg_tps = new_tokens / avg_latency if avg_latency > 0 else 0.0

    peak_memory_mb = None
    if device.type == "cuda":
        peak_memory_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    result = {
        "prompt": prompt,
        "input_tokens": int(input_ids.shape[1]),
        "new_tokens": int(new_tokens),
        "warmup_runs": warmup_runs,
        "test_runs": test_runs,
        "latencies_sec": latencies,
        "avg_latency_sec": avg_latency,
        "min_latency_sec": min_latency,
        "max_latency_sec": max_latency,
        "std_latency_sec": std_latency,
        "avg_tokens_per_sec": avg_tps,
        "peak_memory_mb": peak_memory_mb,
        "output_text": output_text,
    }
    return result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtype", type=str, default="fp32", choices=["fp32", "fp16", "bf16"])
    parser.add_argument("--prompt", type=str, default="Hello, I am testing low precision inference performance.")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--warmup-runs", type=int, default=3)
    parser.add_argument("--test-runs", type=int, default=10)
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"

    model_path = find_model_path()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = get_dtype(args.dtype)

    supported, reason = device_supports_dtype(device, dtype)
    if not supported:
        result = {
            "status": "skipped",
            "reason": reason,
            "device": str(device),
            "dtype": args.dtype,
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "hip_version": getattr(torch.version, "hip", None),
            "model_path": model_path,
        }
        os.makedirs(os.path.dirname(args.output), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    tokenizer, model = load_model_and_tokenizer(model_path, dtype, device)

    gpu_name = None
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)

    result = benchmark_generation(
        model=model,
        tokenizer=tokenizer,
        device=device,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        warmup_runs=args.warmup_runs,
        test_runs=args.test_runs,
    )

    result.update({
        "status": "ok",
        "device": str(device),
        "gpu_name": gpu_name,
        "dtype": args.dtype,
        "torch_dtype": str(dtype),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "hip_version": getattr(torch.version, "hip", None),
        "model_path": model_path,
        "model_class": type(model).__name__,
        "tokenizer_class": type(tokenizer).__name__,
    })

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(json.dumps(result, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
PY

cat > quantization/run_precision_tests.sh <<'SH'
#!/usr/bin/env bash
set -e

mkdir -p quantization/results
mkdir -p quantization/logs

export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

echo "[1/3] Running FP32 benchmark..."
python3 quantization/benchmark_precision.py \
  --dtype fp32 \
  --output quantization/results/fp32.json \
  > quantization/logs/fp32.log 2>&1

echo "[2/3] Running FP16 benchmark..."
python3 quantization/benchmark_precision.py \
  --dtype fp16 \
  --output quantization/results/fp16.json \
  > quantization/logs/fp16.log 2>&1

echo "[3/3] Running BF16 benchmark..."
python3 quantization/benchmark_precision.py \
  --dtype bf16 \
  --output quantization/results/bf16.json \
  > quantization/logs/bf16.log 2>&1 || true

python3 - <<'PY'
import json
from pathlib import Path

files = [
    "quantization/results/fp32.json",
    "quantization/results/fp16.json",
    "quantization/results/bf16.json",
]

summary = {}
for f in files:
    p = Path(f)
    if p.exists():
        with open(p, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        summary[p.stem] = data

with open("quantization/results/summary.json", "w", encoding="utf-8") as out:
    json.dump(summary, out, indent=2, ensure_ascii=False)

print("Wrote quantization/results/summary.json")
PY

echo
echo "Done."
echo "Generated:"
echo "  quantization/results/fp32.json"
echo "  quantization/results/fp16.json"
echo "  quantization/results/bf16.json"
echo "  quantization/results/summary.json"
echo "Logs:"
echo "  quantization/logs/fp32.log"
echo "  quantization/logs/fp16.log"
echo "  quantization/logs/bf16.log"
SH

chmod +x quantization/run_precision_tests.sh

echo "Created:"
echo "  quantization/benchmark_precision.py"
echo "  quantization/run_precision_tests.sh"
echo "  quantization/results/"
echo "  quantization/logs/"
echo
echo "Next step:"
echo "  ./quantization/run_precision_tests.sh"


