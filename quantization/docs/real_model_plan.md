# C8 Real Model Inference Validation

## Goal
Validate low-precision inference behavior on a real transformer language model rather than a toy MLP.

## Model
- Default model: `distilgpt2`
- Framework: Hugging Face Transformers + PyTorch

## Precision Modes
- FP32
- FP16 (on CUDA)

## Metrics
- model loading success
- forward-pass latency
- text generation latency
- generated tokens per second
- peak GPU memory usage

## Deliverables
- `real_model/benchmark_real_model.py`
- `real_model_report.md`

## Notes
This stage focuses on practical inference benchmarking for a small real model in the current environment. It is intended to complement the toy-model precision experiments from C7.
