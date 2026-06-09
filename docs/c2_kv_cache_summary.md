## Objective

This stage evaluates the impact of KV-cache on autoregressive decoding performance in a tiny decoder-only transformer implemented in PyTorch.

The goal is to compare:

1. **No-cache decode**: recompute the full sequence at every generation step
2. **KV-cache decode**: reuse previously computed key/value tensors and only process the newest token during decode

---

## Implementation Overview

### Model
A small decoder-only transformer was used for experimentation.

Typical benchmark configuration:
- vocab size: 32000
- hidden size: 256
- number of layers: 2
- number of heads: 4
- max sequence length: 512
- dtype: FP16 / FP32

### Decode Paths
- `kv_cache/no_cache_decode.py`
  - naive autoregressive generation
  - recomputes attention over the full sequence every step

- `kv_cache/kv_cache_decode.py`
  - performs one full prefill pass
  - reuses cached K/V tensors during token-by-token decode

### Benchmark Script
- `benchmarks/benchmark_kv_cache.py`

Measured metrics:
- prefill latency
- total decode time
- tokens/sec
- TPOT (time per output token)
- speedup vs no-cache
- peak allocated / reserved GPU memory

---

## Experimental Setup

### Environment
Benchmark executed on a CUDA-enabled GPU environment.

### Main command used for the more stable FP16 experiment

```bash
python3 benchmarks/benchmark_kv_cache.py \
  --dtype fp16 \
  --batch-sizes 1 2 \
  --seq-lens 32 64 128 256 \
  --max-new-tokens 32 \
  --hidden-size 256 \
  --num-layers 2 \
  --num-heads 4 \
  --warmup 3 \
  --repeat 10 \
  --out-csv benchmarks/results/c2/latest/kv_cache_comparison_fp16_len32.csv