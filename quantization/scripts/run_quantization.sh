#!/usr/bin/env bash
set -e

MODEL_PATH="./hf_models/distilgpt2"
OUT_DIR="quantization/results"
PROMPT="Hello, I am testing low precision and quantized inference performance."

mkdir -p "$OUT_DIR"

python3 quantization/benchmark_quantization.py \
  --model-path "$MODEL_PATH" \
  --precision fp32 \
  --prompt "$PROMPT" \
  --output "$OUT_DIR/fp32.json"

python3 quantization/benchmark_quantization.py \
  --model-path "$MODEL_PATH" \
  --precision fp16 \
  --prompt "$PROMPT" \
  --output "$OUT_DIR/fp16.json"

python3 quantization/benchmark_quantization.py \
  --model-path "$MODEL_PATH" \
  --precision bf16 \
  --prompt "$PROMPT" \
  --output "$OUT_DIR/bf16.json"

python3 quantization/benchmark_quantization.py \
  --model-path "$MODEL_PATH" \
  --precision int8 \
  --prompt "$PROMPT" \
  --output "$OUT_DIR/int8.json"

python3 quantization/benchmark_quantization.py \
  --model-path "$MODEL_PATH" \
  --precision int4 \
  --prompt "$PROMPT" \
  --output "$OUT_DIR/int4.json"

python3 - <<'PY'
import json
from pathlib import Path

out_dir = Path("quantization/results")
files = ["fp32.json", "fp16.json", "bf16.json", "int8.json", "int4.json"]
summary = []

for name in files:
    path = out_dir / name
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            summary.append(json.load(f))

with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)

print("Saved summary to quantization/results/summary.json")
PY
