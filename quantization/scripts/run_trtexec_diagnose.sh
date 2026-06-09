#!/usr/bin/env bash
set -e

MODEL="quantization/results/last_token_output_scaling/distilgpt2_forward_fp16_last_logits.onnx"

echo "================================================================================"
echo "[Check] current dir"
echo "================================================================================"
pwd
ls -lh "${MODEL}"

echo
echo "================================================================================"
echo "[Check] trtexec version"
echo "================================================================================"
which trtexec || true
trtexec --version || true

echo
echo "================================================================================"
echo "[TRTEXEC] batch=1 seq_len=64, with transfers"
echo "================================================================================"

trtexec \
  --onnx="${MODEL}" \
  --fp16 \
  --shapes=input_ids:1x64,attention_mask:1x64 \
  --warmUp=1000 \
  --duration=10 \
  --iterations=1000 \
  --useSpinWait

echo
echo "================================================================================"
echo "[TRTEXEC] batch=1 seq_len=64, no data transfers"
echo "================================================================================"

trtexec \
  --onnx="${MODEL}" \
  --fp16 \
  --shapes=input_ids:1x64,attention_mask:1x64 \
  --warmUp=1000 \
  --duration=10 \
  --iterations=1000 \
  --useSpinWait \
  --noDataTransfers

echo
echo "================================================================================"
echo "[TRTEXEC] batch=1 seq_len=64, CUDA Graph, no data transfers"
echo "================================================================================"

trtexec \
  --onnx="${MODEL}" \
  --fp16 \
  --shapes=input_ids:1x64,attention_mask:1x64 \
  --warmUp=1000 \
  --duration=10 \
  --iterations=1000 \
  --useSpinWait \
  --useCudaGraph \
  --noDataTransfers

echo
echo "================================================================================"
echo "[TRTEXEC] batch=4 seq_len=64 fixed, with transfers"
echo "================================================================================"

trtexec \
  --onnx="${MODEL}" \
  --fp16 \
  --shapes=input_ids:4x64,attention_mask:4x64 \
  --warmUp=1000 \
  --duration=10 \
  --iterations=1000 \
  --useSpinWait

echo
echo "================================================================================"
echo "[TRTEXEC] batch=4 seq_len=64 fixed, no data transfers"
echo "================================================================================"

trtexec \
  --onnx="${MODEL}" \
  --fp16 \
  --shapes=input_ids:4x64,attention_mask:4x64 \
  --warmUp=1000 \
  --duration=10 \
  --iterations=1000 \
  --useSpinWait \
  --noDataTransfers

echo
echo "================================================================================"
echo "[TRTEXEC] batch=4 seq_len=64 fixed, CUDA Graph, no data transfers"
echo "================================================================================"

trtexec \
  --onnx="${MODEL}" \
  --fp16 \
  --shapes=input_ids:4x64,attention_mask:4x64 \
  --warmUp=1000 \
  --duration=10 \
  --iterations=1000 \
  --useSpinWait \
  --useCudaGraph \
  --noDataTransfers
