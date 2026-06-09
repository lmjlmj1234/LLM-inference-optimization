# Project Structure

Generated after reorganization. See `MANIFEST_before_reorg.txt` and `MANIFEST_after_reorg.txt` for full file listings with sizes and timestamps.

## Top-level layout (excluding `archive/`)

```
.
├── benchmarks/                        # Benchmark scripts + results
│   └── results/                       # CSV/data results per experiment stage
│       ├── C1/                        # CUDA baseline results
│       ├── attention_fp16_bs1/        # Attention benchmark results
│       ├── c2/                        # KV cache benchmark results
│       └── c3/                        # torch.compile benchmark results
├── cuda_kernels/                      # CUDA kernel experiments (vector_add, matmul)
├── docs/                              # Documentation and experiment reports
│   └── PROJECT_STRUCTURE.md           # This file
├── hf_models/                         # HuggingFace model copy (duplicate of local_distilgpt2, pending review)
│   └── distilgpt2/
├── hip_kernels/                       # HIP kernel experiments (1 toy kernel)
├── kv_cache/                          # KV cache implementation
├── local_distilgpt2/                  # Local model weights (DistilGPT2)
├── models/                            # Model definitions (TinyTransformer V1 & V2)
├── quantization/                      # Quantization & ONNX Runtime / TensorRT experiments
│   ├── results/                       # Benchmark result CSV/JSON
│   ├── docs/                          # Reports and notes (moved from quantization/)
│   ├── scripts/                       # Shell scripts (moved from quantization/)
│   └── logs/                          # Experiment logs (moved from quantization/)
├── scripts/                           # Utility scripts
├── archive/                           # Archived/cache files
│   ├── trt_cache/                     # TensorRT engine cache (13 dirs, ~3.1 GB)
│   ├── ort_profiles/                  # ONNX Runtime profiling JSONs
│   │   └── quantization/              # ...from quantization/ root
│   ├── onnx_models/                   # Exported ONNX models (~1.7 GB)
│   ├── benchmark_results/             # Root-level benchmark_results/
│   ├── profiling/                     # Empty (placeholder)
│   └── correctness_tests/             # Correctness smoke test data
├── README.md
├── environment.md
├── requirements.txt
├── MANIFEST_before_reorg.txt
├── MANIFEST_after_reorg.txt
```

## Key files by category

### Documentation (docs/)
- `c1_summary.md` — CUDA baseline summary
- `c2_kv_cache_summary.md` — KV cache experiment summary
- `c34_summary.md` — torch.compile experiment summary
- `attention_analysis.md` — Attention optimization analysis
- `attention_report.md` — Attention benchmark report
- `benchmarks_commands.md` — Command reference for benchmarks
- `FP16 vs FP32.md` — FP16/FP32 comparison data
- `cuda_kernel_benchmark_report.md` — CUDA kernel benchmark report

### Core code (src/)
- `models/tiny_transformer.py` — TinyTransformer V1 (with KV cache)
- `models/tiny_transformer_v2.py` — TinyTransformer V2 (preallocated KV cache)
- `kv_cache/kv_cache_decode.py` — KV cache decode (V1)
- `kv_cache/kv_cache_decode_v2.py` — KV cache decode (V2)
- `kv_cache/no_cache_decode.py` — Naive decode without KV cache (baseline)
- `kv_cache/paged_attetion_notes_zh.md` — Paged Attention notes (Chinese)

### CUDA/HIP kernels
- `cuda_kernels/vector_add.cu` — CUDA vector add toy kernel
- `cuda_kernels/matmul_compare.cu` — CUDA matmul comparison
- `cuda_kernels/vector_add` and `cuda_kernels/matmul_compare` — compiled binaries
- `hip_kernels/attetion_toy.hip` — HIP attention toy kernel

### Benchmark scripts
- `benchmarks/benchmark_kv_cache.py` — KV cache benchmark (V1)
- `benchmarks/benchmark_kv_cache_v2.py` — KV cache benchmark (V2)
- `benchmarks/benchmark_kv_cache_stage_breakdown.py` — Stage breakdown
- `benchmarks/benchmark_pytorch_cuda.py` — PyTorch CUDA baseline
- `benchmarks/benchmark_pytorch_rocm.py` — PyTorch ROCm baseline (preliminary)
- `benchmarks/benchmark_vllm_vs_hf.py` — vLLM vs HF comparison (preliminary)
- `benchmarks/benchmark_tiny_transformer_cuda_v0.py` — Tiny Transformer CUDA v0
- `benchmarks/benchmark_tiny_transformer_cuda_v1.py` — Tiny Transformer CUDA v1
- `benchmarks/benchmark_single_decode_step.py` — Single decode step benchmark
- `benchmarks/benchmark_compile_single_decode.py` — torch.compile decode
- `benchmarks/benchmark_compile_stage_breakdown.py` — compile stage breakdown
- `benchmarks/benchmark_compile_stage_breakdown_v2.py` — compile stage breakdown v2
- `benchmarks/attention_benchmark.py` — Attention benchmark

### Quantization & ORT/TRT scripts (quantization/)
- `quantization/benchmark_ort_providers.py` — ORT execution provider comparison
- `quantization/benchmark_onnx_forward.py` — ONNX forward benchmark
- `quantization/benchmark_onnx_forward_basic.py` — ONNX forward basic
- `quantization/benchmark_onnx_forward_v1.py` — ONNX forward v1
- `quantization/benchmark_onnxruntime.py` — ONNX Runtime benchmark
- `quantization/benchmark_low_precision_v2.py` — Low precision benchmark
- `quantization/benchmark_precision.py` — Precision benchmark
- `quantization/benchmark_quantization.py` — Quantization benchmark
- `quantization/benchmark_real_model.py` — Real model benchmark
- `quantization/benchmark_torch_forward.py` — Torch forward benchmark
- `quantization/c10_trt_int8_builder_tuning.py` — TensorRT INT8 builder tuning
- `quantization/c11_llm_kv_prefill_decode_benchmark.py` — KV prefill/decode hybrid benchmark
- `quantization/c22_llm_kv_memcpy_fallback_benchmark.py` — ORT memcpy fallback analysis
- `quantization/c7_int8_explore.py` — INT8 exploration
- `quantization/c7_patch_all_bias_dq_v2.py` — Bias DQ patching
- `quantization/c7_patch_qdq_bias.py` — QDQ bias patching
- `quantization/c7_regen_trt_friendly_qdq_no_patch.py` — TRT-friendly QDQ
- `quantization/c7_test_trt_int8_session_disable_opt_lowmem.py` — TRT INT8 session test
- `quantization/c7_test_trt_int8_session_no_patch.py` — TRT INT8 no-patch test
- `quantization/c7_test_trt_int8_session_patch_bias_disable_opt.py` — TRT INT8 patch test
- `quantization/c7_trt_int8_random_calib.py` — TRT INT8 random calibration
- `quantization/c8_check_trt_partition_verbose.py` — TRT partition check
- `quantization/c8_run_trt_int8_infer_test.py` — TRT INT8 inference test
- `quantization/c9_benchmark_perf_compare.py` — TRT perf comparison
- `quantization/export_onnx_forward_full_logits.py` — ONNX export (full logits)
- `quantization/export_onnx_forward_last_logits.py` — ONNX export (last logits)
- `quantization/analyze_ort_fallback_and_memcpy.py` — ORT fallback analysis
- `quantization/summarize_last_token_scaling.py` — Last token scaling summary
- `quantization/profile_trt_ep.py` — TRT EP profiling
- `quantization/ort_profile_diagnose.py` — ORT profile diagnosis
- `quantization/test_cuda_ep_session.py` — CUDA EP session test
- `quantization/test_trt_ep_run.py` — TRT EP run test
- `quantization/test_trt_ep_session.py` — TRT EP session test

## Removed items
- `__pycache__/` (3 dirs) — Python bytecode cache, auto-generated
- `ort_trt_profile_cache/` — empty directory
- `profiling/profiling_results/` — empty directory
- `serving/` — empty directory
- `trt_cache_kv_int8_qdq_decode/`, `trt_cache_kv_int8_qdq_prefill/` — empty directories
- `trt_engine_cache_int8_random/`, `trt_engine_cache_int8_random_disable_opt/` — empty directories

## Pending review
- `hf_models/distilgpt2/` — Contains identical core files as `local_distilgpt2/` (config.json, pytorch_model.bin, vocab.json, merges.txt, etc. all match by MD5). Additional files: `special_tokens_map.json`, `download_distilgpt2.py`, and HuggingFace download cache remnants (`.cache/`). Not reorganized.

## Experiment stage reference
| Stage | Focus | Date |
|-------|-------|------|
| C1 | CUDA Baseline (prefill/decode) | 2026-04-23 |
| C2 | KV Cache (V1 dynamic, V2 preallocated) | 2026-04-24 |
| C3/C4 | torch.compile optimization | 2026-04-28 |
| C7 | INT8 Quantization exploration | 2026-05-07 |
| C8 | TensorRT INT8 inference test | 2026-05-13 |
| C9 | TensorRT FP16 vs INT8 benchmark | 2026-05-13 |
| C10 | TensorRT INT8 builder tuning | 2026-05-13 |
| C11 | KV prefill+decode hybrid (CUDA+TRT) | 2026-05-14 |
| C22 | ORT memcpy fallback analysis | 2026-05-19 |
