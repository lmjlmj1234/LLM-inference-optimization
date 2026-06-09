import onnxruntime as ort

model = "./quantization/results/distilgpt2_forward_int8_qdq_trt_no_patch.onnx"

trt_options = {
    "trt_fp16_enable": True,
    "trt_int8_enable": True,
    "trt_engine_cache_enable": True,
    "trt_engine_cache_path": "./trt_engine_cache_int8_random",
    "trt_timing_cache_enable": True,
    "trt_builder_optimization_level": 5,
}

print("providers:", ort.get_available_providers())

sess = ort.InferenceSession(
    model,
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

print("TensorRT INT8 session created successfully.")
