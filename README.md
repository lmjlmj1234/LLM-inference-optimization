项目 C 本质上是一个“面向 AMD/ROCm 生态的 LLM 推理系统优化项目”，主轴属于 AI 推理引擎/框架/性能优化工程方向，同时部分覆盖高性能计算工程方法论，少量延伸到服务系统与应用工程。

更具体地说：
主轴：AI 推理引擎 / AI 框架性能优化 / 推理系统工程
方法论支撑：高性能计算（HPC）分析与内核优化
外延能力：推理服务化与调度





# LLM AMD GPU Inference Optimization

![Status](https://img.shields.io/badge/status-C1%20completed-blue)
![Focus](https://img.shields.io/badge/focus-inference%20optimization-green)
![Backend](https://img.shields.io/badge/backend-PyTorch%20CUDA-orange)
![Stage](https://img.shields.io/badge/next-KV--cache%20decode-purple)

A local, offline transformer inference optimization project focused on benchmarking, decode-path analysis, and system-level performance tuning.

> Current local development uses CUDA for methodology validation.  
> Long-term optimization ideas are intended to transfer to AMD GPU inference scenarios.

---

## Table of Contents

- [Overview](#overview)
- [Why This Project](#why-this-project)
- [Current Progress](#current-progress)
- [C1: Offline CUDA Baseline](#c1-offline-cuda-baseline)
- [Key Results](#key-results)
- [Project Structure](#project-structure)
- [How to Run](#how-to-run)
- [Benchmark Outputs](#benchmark-outputs)
- [Documentation](#documentation)
- [Roadmap](#roadmap)
- [Resume-style Summary](#resume-style-summary)

---

## Overview

Scope
This project covers the following capabilities:

ROCm / PyTorch ROCm environment setup
GPU profiling
   torch.profiler
   rocprof / rocprofv2
   Omniperf
   Omnitrace
   rocm-smi
   HIP events
Transformer inference understanding
   prefill
   decode
   token-by-token generation
   causal attention
KV cache optimization
   no-cache vs KV-cache
   KV-cache memory analysis
   performance under different batch sizes and sequence lengths
   paged KV cache understanding
Attention optimization
   vanilla attention
   causal masking
   FlashAttention ideas
   paged attention
   GQA / MQA
HIP kernel optimization
   vector add
   reduction
   transpose
   tiled matmul
   softmax
   layernorm
   toy attention
ROCm backend comparison
   PyTorch ROCm eager
   torch.compile ROCm
   ONNX Runtime ROCm
   vLLM ROCm
   Triton on AMD (if supported)
   MIGraphX (optional)
Low-precision and quantized inference
   FP32 / FP16 / BF16 / INT8 / INT4
Serving and batching/scheduling
   simple HTTP server
   request queue
   static batching
   dynamic batching
   continuous batching concepts
   streaming output
Benchmarking and performance reporting
   latency
   throughput / tokens/s
   TTFT
   TPOT
   GPU memory
   GPU utilization
   HBM bandwidth
   batch-size scaling
   sequence-length scaling
   prefill/decode breakdown
Roofline and memory-bound analysis
   arithmetic intensity
   FLOPs estimation
   memory-traffic estimation
   compute-bound vs memory-bound analysis

---

Project Stages
C1: ROCm Environment + Baseline Benchmark
Goal:

establish the ROCm environment
build a reproducible baseline
benchmark real small LLMs on PyTorch ROCm eager
Deliverables:

environment.md
benchmarks/benchmark_pytorch_rocm.py
benchmarks/benchmark_report.md



C2: Transformer Inference Path Decomposition
Goal:

implement a tiny decoder-only transformer
fully understand prefill, decode, and greedy generation
Deliverables:

models/tiny_transformer.py
kv_cache/no_cache_decode.py
kv_cache/kv_cache_decode.py
docs/transformer_inference.md



C3: KV Cache Optimization Experiments
Goal:

evaluate the performance impact of KV cache design
compare dynamic cache growth vs preallocated cache with in-place updates
Deliverables:

kv_cache/kv_cache_memory_analysis.py
kv_cache/kv_cache_report.md



C4: Execution-Path Optimization with torch.compile
Goal:

compare eager vs compiled inference
study compile effects on prefill, decode, and dynamic cache paths
Deliverables:

benchmarks/benchmark_torch_compile_rocm.py
docs/compile_path_analysis.md



C5: Low-Level GPU Kernel Optimization Study (implemented with CUDA on NVIDIA)
Goal:

demonstrate low-level GPU programming and optimization skills
Deliverables:

hip_kernels/
kernel_benchmark_report.md

由于当前开发机器为 NVIDIA + WSL2，无法使用 ROCm/HIP 编译工具链，因此将原计划中的 HIP kernel optimization 阶段调整为 CUDA-based GPU kernel optimization study，以保留低层 GPU kernel 编写、benchmark 和优化分析这一核心学习目标。后续若切换到 ROCm 环境，可再将相同思路迁移回 HIP。
C5核心：
1、学会写低层 GPU kernel
2、理解并行执行模型
3、做 benchmark
4、做 naive -> optimized 的对比
5、学会解释性能差异

概念	HIP	CUDA
GPU kernel	__global__	__global__
线程索引	threadIdx.x	threadIdx.x
block 索引	blockIdx.x	blockIdx.x
每块线程数	blockDim.x	blockDim.x
分配显存	hipMalloc	cudaMalloc
拷贝数据	hipMemcpy	cudaMemcpy
同步	hipDeviceSynchronize	cudaDeviceSynchronize

C6: Attention / FlashAttention / Paged Attention Study
Goal:

analyze attention bottlenecks and advanced optimization directions
study paged attention, FlashAttention ideas, and attention kernel behavior
Deliverables:

hip_kernels/attention_toy.hip
benchmarks/attention_benchmark.py
kv_cache/paged_attention_notes.md
attention_report.md



C7: ONNX Runtime and TensorRT Deployment Optimization Experiments

Goal
Build and evaluate an end-to-end GPU inference optimization pipeline for Transformer-based language models.

The experiments focus on progressively improving deployment performance through:

1. PyTorch eager-mode baselines
   - FP32 baseline
   - FP16 baseline

2. ONNX Runtime CUDA baselines
   - FP32 ONNX Runtime
   - FP16 ONNX Runtime
   - correctness validation against PyTorch outputs

3. ONNX Runtime engineering optimizations
   - graph optimization levels
   - provider selection
   - fixed batch size and sequence length benchmarking
   - static-shape vs dynamic-shape ONNX export
   - CUDA I/O binding to reduce host-device transfer overhead

4. TensorRT Execution Provider optimization
   - TensorRT FP16 inference
   - engine build overhead
   - engine caching
   - steady-state latency comparison against ONNX Runtime CUDA EP

5. INT8 deployment exploration
   - ONNX Runtime dynamic quantization as a CPU-oriented baseline
   - TensorRT INT8 calibration workflow
   - accuracy, latency, throughput, and deployment-complexity trade-offs

Evaluation metrics include:

- average latency
- minimum latency
- maximum latency
- throughput
- numerical correctness against PyTorch
- backend/provider behavior
- memory transfer overhead
- graph optimization effects
- calibration and deployment complexity


把现有 DistilGPT2 的 PyTorch forward 导出为 ONNX，并比较 PyTorch forward 与 ONNX Runtime forward 的性能与输出一致性。

C8: ROCm Backend Comparison
Goal:

compare PyTorch eager, torch.compile, ONNX Runtime, vLLM, and other ROCm backends
Deliverables:

benchmarks/benchmark_onnxruntime_rocm.py
benchmarks/benchmark_vllm_rocm.py
backend_comparison_report.md
 
C9: Serving + Batching/Scheduling Optimization
Goal:

move from single-request inference to multi-request serving
Deliverables:

serving/simple_server.py
serving/batching_scheduler.py
serving/serving_report.md


C10: Roofline Analysis + Final System Report
Goal:

summarize all optimization stages under a unified performance-analysis framework
Deliverables:

docs/roofline_analysis.md
docs/final_report.md
 

---

## Current Progress

### Completed
- [x] C1: offline CUDA baseline for tiny decoder-only transformer
- [x] FP16 vs FP32 comparison
- [x] no-cache autoregressive decode benchmark
- [x] run-based output management
- [x] benchmark reports, config snapshots, and environment capture

### In Progress / Next
- [ ] C2/C3: KV-cache-aware decode implementation
- [ ] no-cache vs KV-cache decode comparison
- [ ] decode latency and TPOT improvement measurement

---

## C1: Offline CUDA Baseline

### Objective
Build a fully local benchmark for decoder-only transformer inference without external model downloads or internet dependency.

### What was implemented
- a randomly initialized tiny decoder-only transformer,
- synthetic token benchmark,
- prefill latency measurement,
- naive autoregressive decode **without KV cache**,
- FP16 and FP32 comparison,
- peak GPU memory tracking,
- per-run benchmark outputs with configuration and environment snapshots.

### Model configuration
Example tiny model setup:
- hidden size: 256
- layers: 2
- heads: 4
- vocab size: 32000
- max sequence length: 512

### Why no-cache decode?
The decode path in C1 intentionally recomputes the full sequence for each generated token.

This is inefficient by design, but it provides the correct baseline for later KV-cache optimization.  
Without a clean no-cache baseline, later speedup claims would be difficult to interpret.

---

## Key Results

### Main observations
1. **FP16 significantly reduces memory usage**
   - This is the clearest and most stable result in C1.
   - Peak allocated memory is consistently much lower in FP16 than FP32.

2. **Throughput differences are workload-dependent**
   - In this tiny benchmark, FP16 does not always outperform FP32.
   - Small model size and short decode length make runtime overhead and noise more visible.

3. **Batching generally improves aggregate throughput**
   - Larger batch sizes usually increase tokens/s by improving GPU utilization.

4. **C1 establishes a valid decode baseline**
   - Even with a tiny model, the benchmark successfully captures the inefficiency of no-cache autoregressive decoding.

### FP16 vs FP32 comparison

| batch | seq_len | fp16 tokens/s | fp32 tokens/s | faster | fp16 peak_alloc_MB | fp32 peak_alloc_MB | memory winner |
| --- | --- | ---: | ---: | --- | ---: | ---: | --- |
| 1 | 32  | 866.11 | 893.51 | FP32 | 49.1 | 89.1 | FP16 |
| 1 | 64  | 608.18 | 816.41 | FP32 | 53.0 | 96.9 | FP16 |
| 1 | 128 | 688.63 | 625.19 | FP16 | 60.9 | 112.6 | FP16 |
| 1 | 256 | 560.16 | 620.22 | FP32 | 76.6 | 144.0 | FP16 |
| 2 | 32  | 1124.24 | 1211.50 | FP32 | 53.8 | 98.5 | FP16 |
| 2 | 64  | 1156.32 | 1272.57 | FP32 | 61.7 | 115.8 | FP16 |
| 2 | 128 | 1082.27 | 1069.78 | FP16 | 77.4 | 145.6 | FP16 |
| 2 | 256 | 1058.76 | 772.20 | FP16 | 108.8 | 208.4 | FP16 |

### Practical takeaway
For later experiments, **FP16 is the preferred baseline** because it provides strong memory savings and competitive throughput.

---

## Project Structure

llm-amd-gpu-inference-optimization/
│
├─ README.md
├─ requirements.txt
├─ environment.md
│
├─ benchmarks/
│  ├─ benchmark_pytorch_rocm.py
│  ├─ benchmark_torch_compile_rocm.py
│  ├─ benchmark_onnxruntime_rocm.py
│  ├─ benchmark_vllm_rocm.py
│  └─ benchmark_report.md
│
├─ models/
│  ├─ tiny_transformer.py
│  ├─ gpt2_loader.py
│  └─ llama_loader.py
│
├─ hip_kernels/
│  ├─ vector_add.hip
│  ├─ reduction.hip
│  ├─ transpose.hip
│  ├─ matmul_tiled.hip
│  ├─ softmax.hip
│  ├─ layernorm.hip
│  └─ attention_toy.hip
│
├─ profiling/
│  ├─ torch_profiler_demo.py
│  ├─ rocprof_commands.md
│  ├─ omniperf_notes.md
│  ├─ omnitrace_notes.md
│  └─ profiling_results/
│
├─ quantization/
│  ├─ fp16_bf16_inference.py
│  ├─ int8_quant_experiment.py
│  ├─ int4_quant_experiment.py
│  └─ quantization_report.md
│
├─ kv_cache/
│  ├─ no_cache_decode.py
│  ├─ kv_cache_decode.py
│  ├─ kv_cache_memory_analysis.py
│  └─ paged_attention_notes.md
│
├─ serving/
│  ├─ simple_server.py
│  ├─ batching_scheduler.py
│  ├─ continuous_batching_notes.md
│  └─ serving_report.md
│
└─ docs/
   ├─ transformer_inference.md
   ├─ compile_path_analysis.md
   ├─ rocm_gpu_optimization_notes.md
   ├─ roofline_analysis.md
   └─ final_report.md


## C2-v1 KV-cache Benchmark Summary

We implemented two decode paths for a tiny decoder-only transformer:
1. naive autoregressive decoding without KV cache
2. autoregressive decoding with KV cache

In FP16 experiments with batch sizes {1, 2}, prompt lengths {32, 64, 128, 256}, and `max_new_tokens=32`, KV-cache decoding consistently outperformed the no-cache baseline.

Observed speedups ranged from **1.03x to 1.71x**, and TPOT was lower in all tested configurations. These results confirm that the KV-cache mechanism is functionally correct and provides measurable decode-time benefits even in a small PyTorch baseline.

Current limitation: the KV cache grows using `torch.cat`, which introduces extra memory movement and likely limits scalability. A preallocated cache design is planned for the next iteration.


## C2-v2 Preallocated KV-cache Benchmark Summary

We implemented two KV-cache variants for autoregressive decoding:
1. V1: dynamic KV-cache growth using `torch.cat`
2. V2: preallocated KV cache with in-place updates

The goal of V2 was to reduce memory movement and cache-management overhead during decoding.

We benchmarked both versions using single-step decode tests and stage-wise latency breakdowns across multiple batch sizes, prompt lengths, and generation lengths, including a larger model setting.

In the current PyTorch eager implementation, **V2 did not show a stable end-to-end advantage over V1**. While V2 improved decode latency in some configurations, the gains were inconsistent and were often offset by higher prefill cost. Total latency was mostly near parity, with some cases slightly faster and others slower.

Scaling the model up and testing longer decode workloads did not change the overall conclusion. These results suggest that dynamic KV-cache concatenation is **not** the main performance bottleneck in this implementation, and preallocating the cache alone is **not sufficient** to deliver robust practical speedup.

Current takeaway: the V2 design is functionally correct, but its performance benefit is limited and configuration-sensitive under the current benchmark setting.

C2-v2 是Eager模式，也是优势不明细原因之一；无法反映实际生产放大效果：同样的计算节省，在低噪音环境下显得更显著

环境的性能
时间分解图：
Eager模式：
┌─────────────────────────────────────────┐
│ 无KV Cache:                              │
│ [████████████████████████████████] 10.0s │
│  计算: 5.0s  Python: 5.0s               │
└─────────────────────────────────────────┘

┌─────────────────────────────────────────┐
│ 有KV Cache:                              │
│ [███████████████] 5.075s                │
│  计算: 0.075s  Python: 5.0s             │
└─────────────────────────────────────────┘

测量加速: 10.0 / 5.075 = 1.97倍

问题: Python开销(5.0s)比计算节省(4.925s)还大！
优化效果被"淹没"了。

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Compile模式：
┌─────────────────────────────────────────┐
│ 无KV Cache:                              │
│ [███████████████████████] 5.25s         │
│  计算: 5.0s  Python: 0.25s              │
└─────────────────────────────────────────┘

┌─────────────────────────────────────────┐
│ 有KV Cache:                              │
│ [█] 0.325s                              │
│  计算: 0.075s  Python: 0.25s            │
└─────────────────────────────────────────┘

测量加速: 5.25 / 0.325 = 16.15倍

效果: Python开销大幅减少，优化效果"凸显"出来！


 C6 定位
名称
C6：Attention / FlashAttention / Paged Attention 理解与实验

一句话目标
在已经完成推理路径、KV cache 和 compile 实验的基础上，进一步分析 attention 计算与 KV 访问的核心瓶颈，并研究更先进的 attention / cache 优化方向。