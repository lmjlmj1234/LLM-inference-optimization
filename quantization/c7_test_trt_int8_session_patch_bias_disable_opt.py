import onnxruntime as ort

model = "./quantization/results/distilgpt2_forward_int8_qdq_trt_patch_bias.onnx"

trt_options = {
    "trt_fp16_enable": True,
    "trt_int8_enable": True,
    "trt_engine_cache_enable": True,
    "trt_engine_cache_path": "./trt_engine_cache_int8_random_disable_opt",
    "trt_timing_cache_enable": True,
    "trt_builder_optimization_level": 5,
}

so = ort.SessionOptions()

# 关键：先完全禁用 ORT 图优化，避免 ORT 运行时插入 Gemm_bias_dq
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL

# 保存 ORT 实际优化后的模型，方便排查
so.optimized_model_filepath = "./debug_trt_int8_disable_all_optimized.onnx"

print("providers:", ort.get_available_providers())
print("model:", model)
print("graph optimization:", so.graph_optimization_level)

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

print("inputs:")
for i in sess.get_inputs():
    print(i.name, i.shape, i.type)

print("outputs:")
for o in sess.get_outputs():
    print(o.name, o.shape, o.type)

print("TensorRT INT8 session created successfully with ORT_DISABLE_ALL.")
