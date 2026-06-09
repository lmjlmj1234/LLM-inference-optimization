#!/usr/bin/env bash
set -e

mkdir -p quantization/results
mkdir -p quantization/logs

export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

python3 quantization/benchmark_precision.py \
  --dtype fp32 \
  --output quantization/results/fp32.json \
  > quantization/logs/fp32.log 2>&1

python3 quantization/benchmark_precision.py \
  --dtype fp16 \
  --output quantization/results/fp16.json \
  > quantization/logs/fp16.log 2>&1

python3 quantization/benchmark_precision.py \
  --dtype bf16 \
  --output quantization/results/bf16.json \
  > quantization/logs/bf16.log 2>&1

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

echo "Done. Check quantization/results and quantization/logs"
