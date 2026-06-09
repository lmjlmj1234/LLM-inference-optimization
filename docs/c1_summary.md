# C1 Summary: Offline CUDA Baseline for Tiny Decoder-Only Transformer

## Goal
The goal of C1 is to establish a local offline inference baseline for a decoder-only transformer on GPU, without relying on internet access or external model downloads.

This stage focuses on:
- separating prefill and decode behavior,
- measuring no-cache autoregressive decoding cost,
- comparing FP16 and FP32 execution,
- collecting throughput and peak memory metrics,
- preparing a baseline for later KV-cache optimization.

---

## Setup
- Platform: WSL2 Ubuntu on Windows host
- GPU: NVIDIA RTX 3060 Laptop GPU
- Framework: PyTorch CUDA
- Model: randomly initialized tiny decoder-only transformer
- Benchmark mode: offline synthetic input benchmark
- No Hugging Face model download required

### Tiny model configuration
- hidden size: 256
- number of layers: 2
- number of heads: 4
- vocab size: 32000
- max sequence length: 512

---

## Benchmark methodology

### Prefill
Prefill measures a single forward pass over the full prompt sequence.

### Decode
Decode uses naive autoregressive generation **without KV cache**.  
For each newly generated token, the model recomputes the full sequence from scratch.

This makes decode intentionally inefficient and suitable as a baseline for later KV-cache comparison.

### Reported metrics
- `prefill_ms`: prompt forward-pass latency
- `decode_latency_s`: total latency to generate output tokens
- `tokens/s`: aggregate generated tokens per second
- `TPOT_ms`: time per output token
- `peak_alloc_MB`: peak allocated GPU memory
- `peak_reserved_MB`: peak reserved GPU memory

---

## Main experiment groups

### A. FP16 sequence-length scaling
Configuration:
- dtype: FP16
- batch sizes: 1, 2
- sequence lengths: 32, 64, 128, 256
- generated tokens: 8

### B. FP32 sequence-length scaling
Configuration:
- dtype: FP32
- batch sizes: 1, 2
- sequence lengths: 32, 64, 128, 256
- generated tokens: 8

---

## Key observations

### 1. FP16 significantly reduces memory usage
Across all tested configurations, FP16 uses substantially less GPU memory than FP32.

Examples:
- batch=1, seq=32
  - FP16 peak allocated: 49.1 MB
  - FP32 peak allocated: 89.1 MB
- batch=2, seq=256
  - FP16 peak allocated: 108.8 MB
  - FP32 peak allocated: 208.4 MB

This is consistent with the expected memory reduction from half precision and is especially important for memory-constrained inference environments.

### 2. Throughput differences between FP16 and FP32 are workload-dependent
In this tiny-model offline benchmark, FP16 does not uniformly outperform FP32 in throughput.

Some configurations favor FP32, while others favor FP16. This is likely caused by:
- small model size,
- short decode length,
- kernel launch overhead,
- measurement noise on small workloads.

Therefore, in C1, FP16 should primarily be interpreted as a memory optimization, while throughput benefits remain workload-dependent.

### 3. Larger batch sizes improve aggregate throughput
Increasing batch size generally improves total generated tokens per second.

Examples:
- FP16, seq=32:
  - batch=1: 866.11 tokens/s
  - batch=2: 1124.24 tokens/s
- FP32, seq=64:
  - batch=1: 816.41 tokens/s
  - batch=2: 1272.57 tokens/s

This indicates that even for a small transformer, batching can improve GPU utilization.

### 4. No-cache decode is sensitive to sequence length
The decode implementation in C1 does not use KV cache.  
Each generated token recomputes the entire sequence, which makes decode more expensive as context grows.

Although the measured trend is somewhat noisy due to the tiny model size, the benchmark successfully establishes the correct baseline behavior for later KV-cache optimization.

---

## Why C1 matters
C1 provides the reference point for all later optimization stages.

This baseline will be used to evaluate:
- KV-cache decode in C2/C3,
- precision and quantization effects in C6,
- batching and serving strategies in C8.

Without a clean no-cache baseline, later speedup claims would be difficult to interpret.

---

## Limitations
- The model is randomly initialized and does not represent real model quality.
- The benchmark uses synthetic tokens rather than real prompts.
- The model is intentionally small, so some latency measurements are noisy.
- The environment is CUDA-based rather than AMD ROCm-based.

However, the benchmark is still useful for validating inference methodology and system-level optimization patterns.

---

## Conclusion
C1 successfully established an offline local GPU benchmarking pipeline for decoder-only transformer inference.

The main conclusions are:
- FP16 provides clear memory savings over FP32.
- Throughput differences are not uniform at tiny scale.
- Larger batches generally improve aggregate throughput.
- No-cache decode provides a meaningful baseline for future KV-cache optimization.

C1 is complete enough to support the next phase: implementing and benchmarking KV-cache decode.
