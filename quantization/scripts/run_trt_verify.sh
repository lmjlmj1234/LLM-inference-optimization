#!/usr/bin/env bash
set -e

MODEL="quantization/results/last_token_output_scaling/distilgpt2_forward_fp16_last_logits.onnx"

echo "================================================================================"
echo "[Test A] batch=1 seq_len=64 TensorRT CUDA Graph true cache hit verification"
echo "================================================================================"

rm -rf ~/.cache/ort_trt_cache_b1_s64_graph
mkdir -p ~/.cache/ort_trt_cache_b1_s64_graph

echo
echo "--------------------------------------------------------------------------------"
echo "[A1] First run: generate TensorRT engine for batch=1 seq=64 graph"
echo "--------------------------------------------------------------------------------"

python3 benchmark_ort_providers.py \
  --model "${MODEL}" \
  --batch-size 1 \
  --seq-len 64 \
  --warmup 10 \
  --iters 100 \
  --skip-cpu \
  --trt-cache ~/.cache/ort_trt_cache_b1_s64_graph \
  --trt-cuda-graph-enable

echo
echo "--------------------------------------------------------------------------------"
echo "[A2] Second run: true TensorRT cache hit for batch=1 seq=64 graph"
echo "--------------------------------------------------------------------------------"

python3 benchmark_ort_providers.py \
  --model "${MODEL}" \
  --batch-size 1 \
  --seq-len 64 \
  --warmup 10 \
  --iters 100 \
  --skip-cpu \
  --trt-cache ~/.cache/ort_trt_cache_b1_s64_graph \
  --trt-cuda-graph-enable


echo
echo "================================================================================"
echo "[Test B] batch=4 seq_len=64 TensorRT fixed profile verification"
echo "================================================================================"

rm -rf ~/.cache/ort_trt_cache_b4_s64_fixedprofile
mkdir -p ~/.cache/ort_trt_cache_b4_s64_fixedprofile

echo
echo "--------------------------------------------------------------------------------"
echo "[B1] First run: generate TensorRT engine for batch=4 seq=64 fixed profile"
echo "--------------------------------------------------------------------------------"

python3 benchmark_ort_providers.py \
  --model "${MODEL}" \
  --batch-size 4 \
  --seq-len 64 \
  --warmup 10 \
  --iters 100 \
  --skip-cpu \
  --trt-cache ~/.cache/ort_trt_cache_b4_s64_fixedprofile \
  --trt-fixed-profile

echo
echo "--------------------------------------------------------------------------------"
echo "[B2] Second run: true TensorRT cache hit for batch=4 seq=64 fixed profile"
echo "--------------------------------------------------------------------------------"

python3 benchmark_ort_providers.py \
  --model "${MODEL}" \
  --batch-size 4 \
  --seq-len 64 \
  --warmup 10 \
  --iters 100 \
  --skip-cpu \
  --trt-cache ~/.cache/ort_trt_cache_b4_s64_fixedprofile \
  --trt-fixed-profile

echo
echo "================================================================================"
echo "All benchmark runs completed."
echo "Please send me the latest JSON files under benchmark_results/."
echo "================================================================================"
