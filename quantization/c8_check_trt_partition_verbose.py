import onnxruntime as ort

model = "./quantization/results/distilgpt2_forward_int8_qdq_trt_patch_bias.onnx"

trt_options = {
    "trt_int8_enable": "True",
    "trt_fp16_enable": "True",
    "trt_engine_cache_enable": "True",
    "trt_engine_cache_path": "./trt_engine_cache_int8_lowmem",
    "trt_timing_cache_enable": "True",
    "trt_builder_optimization_level": "0",
    "trt_max_workspace_size": str(512 << 20),
    "trt_profile_min_shapes": "input_ids:4x64,attention_mask:4x64",
    "trt_profile_opt_shapes": "input_ids:4x64,attention_mask:4x64",
    "trt_profile_max_shapes": "input_ids:4x64,attention_mask:4x64",
}

so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
so.log_severity_level = 0
so.log_verbosity_level = 1

sess = ort.InferenceSession(
    model,
    sess_options=so,
    providers=[
        "TensorrtExecutionProvider",
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ],
    provider_options=[trt_options, {}, {}],
)

print("session providers:", sess.get_providers())
