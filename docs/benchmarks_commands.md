# Benchmark Commands

## C2-v1 KV-cache baseline

### FP32 smoke test
```bash
python3 benchmarks/benchmark_kv_cache.py \
  --dtype fp32 \
  --batch-sizes 1 \
  --seq-lens 64 \
  --max-new-tokens 8 \
  --hidden-size 256 \
  --num-layers 2 \
  --num-heads 4 \
  --repeat 2

### FP16 short decode
```bash
python3 benchmarks/benchmark_kv_cache.py \
  --dtype fp16 \
  --batch-sizes 1 2 \
  --seq-lens 32 64 128 256 \
  --max-new-tokens 8 \
  --hidden-size 256 \
  --num-layers 2 \
  --num-heads 4 \
  --repeat 5 \
  --out-csv benchmarks/results/c2/latest/kv_cache_comparison_fp16.csv


###  FP16 longer decode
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