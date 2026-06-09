import onnxruntime as ort

model = "./quantization/results/distilgpt2_forward_int8_qdq_trt_patch_bias.onnx"

trt_options = {
    # bool 必须用 True/False 字符串
    "trt_int8_enable": "True",
    "trt_fp16_enable": "True",

    "trt_engine_cache_enable": "True",
    "trt_engine_cache_path": "./trt_engine_cache_int8_lowmem",
    "trt_timing_cache_enable": "True",

    # 降低 build 压力
    "trt_builder_optimization_level": "0",
    "trt_max_workspace_size": str(512 << 20),  # 512MB

    # 当前模型输入固定为 [4,64]，所以 profile 也用 4x64
    "trt_profile_min_shapes": "input_ids:4x64,attention_mask:4x64",
    "trt_profile_opt_shapes": "input_ids:4x64,attention_mask:4x64",
    "trt_profile_max_shapes": "input_ids:4x64,attention_mask:4x64",
}

so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL

print("providers:", ort.get_available_providers())
print("model:", model)
print("graph optimization:", so.graph_optimization_level)
print("trt_options:")
for k, v in trt_options.items():
    print(" ", k, "=", v)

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

providers = sess.get_providers()
print("session providers:", providers)

# 防止 CPU fallback 假成功
if "TensorrtExecutionProvider" not in providers:
    raise RuntimeError(
        "TensorRTExecutionProvider is not active. "
        "Session fell back to CPU/CUDA, so this is not a valid TensorRT INT8 session."
    )

print("inputs:")
for i in sess.get_inputs():
    print(i.name, i.shape, i.type)

print("outputs:")
for o in sess.get_outputs():
    print(o.name, o.shape, o.type)

print("TensorRT INT8 session created successfully with ORT_DISABLE_ALL lowmem.")
