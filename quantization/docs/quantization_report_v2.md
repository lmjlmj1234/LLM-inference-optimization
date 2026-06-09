# C7 v2. Low-Precision and Quantization Experiments

## Motivation
This stage evaluates inference-related trade-offs under lower precision settings in the currently available NVIDIA + WSL2 environment. Because full production-grade GPU INT8/INT4 deployment would require additional specialized toolchains, this stage is split into:
1. real GPU floating-point precision benchmarks;
2. lightweight quantization-oriented simulation experiments.

## Deliverables
- `quantization/quantization_plan_v2.md`
- `quantization/benchmark_low_precision_v2.py`
- `quantization_report_v2.md`

## Part A. Real GPU Inference Benchmark

### Model
- Toy MLP with 3 linear layers
- hidden dimension: 4096
- input/output dimension: 4096
- batch size: 32

### Precision Modes
- FP32
- FP16
- BF16

### Hardware / Runtime
- GPU: NVIDIA GeForce RTX 3060
- PyTorch: 2.10.0+cu128
- CUDA available: True

### Results
- FP32 avg latency: `0.8184 ms`
- FP16 avg latency: `0.3924 ms`
- FP16 speedup vs FP32: `2.086 x`
- FP16 max abs diff vs FP32: `2.682507e-04`
- FP16 mean abs diff vs FP32: `4.030357e-05`
- FP16 relative L2 error vs FP32: `5.165678e-04`

- BF16 avg latency: `0.3916 ms`
- BF16 speedup vs FP32: `2.090 x`
- BF16 max abs diff vs FP32: `2.405673e-03`
- BF16 mean abs diff vs FP32: `3.253505e-04`
- BF16 relative L2 error vs FP32: `4.168312e-03`

## Part B. INT8 / INT4 Quantization-Oriented Simulation

### Method
A weight-only symmetric quantization simulation was applied to linear-layer weights:
- INT8
- INT4

The quantized weights were then dequantized back to floating-point values to estimate the output deviation relative to the FP32 model.

### Estimated Parameter Storage
- FP32: `192.05 MB`
- FP16: `96.02 MB`
- BF16: `96.02 MB`
- INT8: `48.01 MB`
- INT4: `24.01 MB`

### Simulated Output Difference
- INT8 max abs diff: `2.782874e-03`
- INT8 mean abs diff: `5.291136e-04`
- INT8 relative L2 error: `6.750918e-03`

- INT4 max abs diff: `5.665301e-02`
- INT4 mean abs diff: `9.608372e-03`
- INT4 relative L2 error: `1.227196e-01`

## Observations
1. Both FP16 and BF16 reduced latency by about 2.09x relative to FP32 on the RTX 3060 in this toy MLP benchmark.
2. FP16 produced smaller numerical deviation than BF16 in this experiment, which is consistent with the different mantissa precision characteristics of the two formats.
3. Weight-only INT8 simulation introduced relatively small output deviation while reducing parameter storage to about 1/4 of FP32.
4. Weight-only INT4 simulation reduced parameter storage to about 1/8 of FP32, but caused substantially larger output deviation than INT8.
5. These results reflect the common engineering trade-off in inference optimization: lower precision improves memory efficiency and may improve runtime performance, but very low-bit quantization can significantly increase numerical distortion.

## Limitations
This study did not include a production-grade TensorRT or ONNX-based INT8/INT4 deployment benchmark because the required toolchain was not available in the current environment. Therefore, FP16/BF16 results represent real GPU inference measurements, while INT8/INT4 results represent simulation-based quantization analysis rather than backend-optimized deployment latency.

## Conclusion
This stage established a practical low-precision study under the current environment:
- real GPU benchmarks for FP32/FP16/BF16;
- simulation-based quantization analysis for INT8/INT4.

The results showed that FP16 and BF16 both provided around 2.09x speedup over FP32 on the tested GPU, while maintaining relatively small output deviations. The INT8/INT4 simulation further illustrated the memory/accuracy trade-off of lower-bit representations: INT8 achieved a strong storage reduction with moderate error increase, while INT4 offered the greatest compression but at much higher numerical distortion.

Although the INT8/INT4 part is not a production-grade deployment benchmark, it still provides meaningful insight into the precision trade-offs relevant to inference engineering. A full TensorRT-based INT8 evaluation is a natural future extension once the required toolchain is available.

