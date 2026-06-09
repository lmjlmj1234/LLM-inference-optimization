#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# last-token output optimization experiment
# ============================================================
#
# 目标：
#   对比 full logits vs last-token logits 在不同 seq_len 下的 latency。
#
# full logits:
#   output name  = logits
#   output shape = [B, S, vocab]
#
# last-token logits:
#   output name  = last_logits
#   output shape = [B, vocab]
#
# 测试两种 latency 模式：
#
# 1. compute-only:
#      input copy 不计入
#      ONNX Runtime GPU compute 计入
#      output copy 不计入
#
# 2. server-realistic:
#      input copy 计入
#      ONNX Runtime GPU compute 计入
#      output copy 计入
#
# ============================================================


# -----------------------------
# 基础配置
# -----------------------------
MODEL_PATH="./hf_models/distilgpt2"

RESULT_DIR="./quantization/results/last_token_output_scaling"
mkdir -p "${RESULT_DIR}"

# 如果你的文件名不同，在这里改。
EXPORT_FULL_SCRIPT="quantization/export_onnx_forward_full_logits.py"
EXPORT_LAST_SCRIPT="quantization/export_onnx_forward_last_logits.py"
BENCH_SCRIPT="quantization/benchmark_onnx_forward.py"

PRECISION="fp16"
PROVIDER="cuda"
GRAPH_OPT_LEVEL="extended"

BATCH_SIZE=1
VOCAB_SIZE=50257

# 导出时用的 dummy max length。
# 注意：ONNX 里 seq_len 是 dynamic axes，所以 benchmark 仍然可以跑不同 seq_len。
EXPORT_MAX_LENGTH=128

OPSET=17

WARMUP_RUNS=50
TEST_RUNS=500

SEQ_LENS=(16 32 64 128 256 512)


# -----------------------------
# ONNX 输出路径
# -----------------------------
FULL_ONNX="${RESULT_DIR}/distilgpt2_forward_${PRECISION}_full_logits.onnx"
LAST_ONNX="${RESULT_DIR}/distilgpt2_forward_${PRECISION}_last_logits.onnx"


echo "============================================================"
echo "[STEP 1] Export full logits ONNX"
echo "============================================================"

python3 "${EXPORT_FULL_SCRIPT}" \
  --model-path "${MODEL_PATH}" \
  --output "${FULL_ONNX}" \
  --precision "${PRECISION}" \
  --max-length "${EXPORT_MAX_LENGTH}" \
  --opset "${OPSET}"


echo ""
echo "============================================================"
echo "[STEP 2] Export last-token logits ONNX"
echo "============================================================"

python3 "${EXPORT_LAST_SCRIPT}" \
  --model-path "${MODEL_PATH}" \
  --output "${LAST_ONNX}" \
  --precision "${PRECISION}" \
  --max-length "${EXPORT_MAX_LENGTH}" \
  --opset "${OPSET}"


echo ""
echo "============================================================"
echo "[STEP 3] Quick correctness check: full logits"
echo "============================================================"

python3 "${BENCH_SCRIPT}" \
  --model-path "${MODEL_PATH}" \
  --onnx-path "${FULL_ONNX}" \
  --output "${RESULT_DIR}/check_full_logits.json" \
  --precision "${PRECISION}" \
  --provider "${PROVIDER}" \
  --graph-opt-level "${GRAPH_OPT_LEVEL}" \
  --batch-size "${BATCH_SIZE}" \
  --seq-len 32 \
  --vocab-size "${VOCAB_SIZE}" \
  --warmup-runs 5 \
  --test-runs 10 \
  --use-io-binding \
  --output-mode full_logits \
  --include-output-copy-in-latency


echo ""
echo "============================================================"
echo "[STEP 4] Quick correctness check: last-token logits"
echo "============================================================"

python3 "${BENCH_SCRIPT}" \
  --model-path "${MODEL_PATH}" \
  --onnx-path "${LAST_ONNX}" \
  --output "${RESULT_DIR}/check_last_logits.json" \
  --precision "${PRECISION}" \
  --provider "${PROVIDER}" \
  --graph-opt-level "${GRAPH_OPT_LEVEL}" \
  --batch-size "${BATCH_SIZE}" \
  --seq-len 32 \
  --vocab-size "${VOCAB_SIZE}" \
  --warmup-runs 5 \
  --test-runs 10 \
  --use-io-binding \
  --output-mode last_logits \
  --include-output-copy-in-latency


echo ""
echo "============================================================"
echo "[STEP 5] Seq_len scaling: compute-only"
echo "============================================================"

for S in "${SEQ_LENS[@]}"; do
  echo ""
  echo "------------------------------------------------------------"
  echo "[compute-only] full logits, seq_len=${S}"
  echo "------------------------------------------------------------"

  python3 "${BENCH_SCRIPT}" \
    --model-path "${MODEL_PATH}" \
    --onnx-path "${FULL_ONNX}" \
    --output "${RESULT_DIR}/compute_only_full_logits_b${BATCH_SIZE}_s${S}.json" \
    --precision "${PRECISION}" \
    --provider "${PROVIDER}" \
    --graph-opt-level "${GRAPH_OPT_LEVEL}" \
    --batch-size "${BATCH_SIZE}" \
    --seq-len "${S}" \
    --vocab-size "${VOCAB_SIZE}" \
    --warmup-runs "${WARMUP_RUNS}" \
    --test-runs "${TEST_RUNS}" \
    --disable-torch-reference \
    --use-io-binding \
    --output-mode full_logits

  echo ""
  echo "------------------------------------------------------------"
  echo "[compute-only] last-token logits, seq_len=${S}"
  echo "------------------------------------------------------------"

  python3 "${BENCH_SCRIPT}" \
    --model-path "${MODEL_PATH}" \
    --onnx-path "${LAST_ONNX}" \
    --output "${RESULT_DIR}/compute_only_last_logits_b${BATCH_SIZE}_s${S}.json" \
    --precision "${PRECISION}" \
    --provider "${PROVIDER}" \
    --graph-opt-level "${GRAPH_OPT_LEVEL}" \
    --batch-size "${BATCH_SIZE}" \
    --seq-len "${S}" \
    --vocab-size "${VOCAB_SIZE}" \
    --warmup-runs "${WARMUP_RUNS}" \
    --test-runs "${TEST_RUNS}" \
    --disable-torch-reference \
    --use-io-binding \
    --output-mode last_logits
done


echo ""
echo "============================================================"
echo "[STEP 6] Seq_len scaling: server-realistic"
echo "============================================================"

for S in "${SEQ_LENS[@]}"; do
  echo ""
  echo "------------------------------------------------------------"
  echo "[server-realistic] full logits, seq_len=${S}"
  echo "------------------------------------------------------------"

  python3 "${BENCH_SCRIPT}" \
    --model-path "${MODEL_PATH}" \
    --onnx-path "${FULL_ONNX}" \
    --output "${RESULT_DIR}/server_realistic_full_logits_b${BATCH_SIZE}_s${S}.json" \
    --precision "${PRECISION}" \
    --provider "${PROVIDER}" \
    --graph-opt-level "${GRAPH_OPT_LEVEL}" \
    --batch-size "${BATCH_SIZE}" \
    --seq-len "${S}" \
    --vocab-size "${VOCAB_SIZE}" \
    --warmup-runs "${WARMUP_RUNS}" \
    --test-runs "${TEST_RUNS}" \
    --disable-torch-reference \
    --use-io-binding \
    --output-mode full_logits \
    --include-input-copy-in-latency \
    --include-output-copy-in-latency

  echo ""
  echo "------------------------------------------------------------"
  echo "[server-realistic] last-token logits, seq_len=${S}"
  echo "------------------------------------------------------------"

  python3 "${BENCH_SCRIPT}" \
    --model-path "${MODEL_PATH}" \
    --onnx-path "${LAST_ONNX}" \
    --output "${RESULT_DIR}/server_realistic_last_logits_b${BATCH_SIZE}_s${S}.json" \
    --precision "${PRECISION}" \
    --provider "${PROVIDER}" \
    --graph-opt-level "${GRAPH_OPT_LEVEL}" \
    --batch-size "${BATCH_SIZE}" \
    --seq-len "${S}" \
    --vocab-size "${VOCAB_SIZE}" \
    --warmup-runs "${WARMUP_RUNS}" \
    --test-runs "${TEST_RUNS}" \
    --disable-torch-reference \
    --use-io-binding \
    --output-mode last_logits \
    --include-input-copy-in-latency \
    --include-output-copy-in-latency
done


echo ""
echo "============================================================"
echo "[DONE] Results saved to:"
echo "${RESULT_DIR}"
echo "============================================================"

