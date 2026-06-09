# TensorRT INT8 QDQ Success Configuration

Model:
- ./quantization/results/distilgpt2_forward_int8_qdq_trt_patch_bias.onnx

Input shape:
- input_ids: [4, 64], int64
- attention_mask: [4, 64], int64

ORT:
- graph_optimization_level = ORT_DISABLE_ALL

TensorRT EP:
- trt_int8_enable = True
- trt_fp16_enable = True
- trt_engine_cache_enable = True
- trt_engine_cache_path = ./trt_engine_cache_int8_lowmem
- trt_timing_cache_enable = True
- trt_builder_optimization_level = 0
- trt_max_workspace_size = 512MB
- profile min/opt/max = 4x64

Reason for ORT_DISABLE_ALL:
- Higher ORT graph optimization levels generated TensorRT-incompatible Gemm_bias_dq / bias DequantizeLinear patterns.

Previous failures:
- Default ORT optimization: TensorRT parser error around Gemm_bias_dq.
- TensorRT builder level 5: WSL OOM kill during engine build.
- Boolean provider options must use True/False strings, not 1/0.
