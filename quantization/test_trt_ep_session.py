import onnxruntime as ort
import time
import os

onnx_path = "./quantization/results/last_token_output_scaling/distilgpt2_forward_fp16_last_logits.onnx"

print("ONNX Runtime version:", ort.__version__)
print("Available providers:", ort.get_available_providers())

trt_cache_dir = "./quantization/results/c7_deployment_optimization/trt_cache"
os.makedirs(trt_cache_dir, exist_ok=True)

providers = [
    (
        "TensorrtExecutionProvider",
        {
            "trt_fp16_enable": True,
            "trt_engine_cache_enable": True,
            "trt_engine_cache_path": trt_cache_dir,
        },
    ),
    "CUDAExecutionProvider",
    "CPUExecutionProvider",
]

sess_options = ort.SessionOptions()
sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED

t0 = time.perf_counter()
session = ort.InferenceSession(
    onnx_path,
    sess_options=sess_options,
    providers=providers,
)
t1 = time.perf_counter()

print("Session providers:", session.get_providers())
print("Session creation time sec:", t1 - t0)

print("Inputs:")
for i in session.get_inputs():
    print(" ", i.name, i.shape, i.type)

print("Outputs:")
for o in session.get_outputs():
    print(" ", o.name, o.shape, o.type)
