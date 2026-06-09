# C7 v2 Low-Precision and Quantization Experiments

## Goal
Evaluate inference-related trade-offs under:
- FP16
- BF16
- INT8
- INT4

using the currently available NVIDIA + WSL2 environment.

## Design Principle
Given the available environment, this stage is split into two parts:

### Part A: Real GPU inference benchmark
Measure actual inference latency for:
- FP32
- FP16
- BF16 (if supported)

### Part B: Quantization-oriented simulation study
Perform lightweight weight-only quantization experiments for:
- INT8
- INT4

to estimate:
- parameter storage reduction
- output deviation relative to FP32
- engineering trade-offs of lower-bit weights

## Deliverables
- `quantization/benchmark_low_precision.py`
- `quantization_report.md`

## Notes
This is a minimal, environment-friendly study. It does not claim to be a production-grade GPU INT8/INT4 inference deployment pipeline. Instead, it provides a practical benchmark for floating-point low precision and a meaningful simulation-based study for lower-bit quantization.
