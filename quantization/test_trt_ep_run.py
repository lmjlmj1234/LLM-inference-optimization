import os
import time
import numpy as np
import onnxruntime as ort

model_path = "quantization/results/last_token_output_scaling/distilgpt2_forward_fp16_last_logits.onnx"
cache_path = os.path.abspath("quantization/results/c7_deployment_optimization/trt_cache")

print("ONNX Runtime:", ort.__version__)
print("Available providers:", ort.get_available_providers())
print("TRT cache path:", cache_path)

os.makedirs(cache_path, exist_ok=True)

sess_options = ort.SessionOptions()
sess_options.log_severity_level = 1

providers = [
    (
        "TensorrtExecutionProvider",
        {
            "trt_fp16_enable": True,
            "trt_engine_cache_enable": True,
            "trt_engine_cache_path": cache_path,
        },
    ),
    "CUDAExecutionProvider",
    "CPUExecutionProvider",
]

t0 = time.perf_counter()
session = ort.InferenceSession(
    model_path,
    sess_options=sess_options,
    providers=providers,
)
t1 = time.perf_counter()

print("Session providers:", session.get_providers())
print("Provider options:", session.get_provider_options())
print("Session creation sec:", t1 - t0)

if "TensorrtExecutionProvider" not in session.get_providers():
    raise RuntimeError(f"TensorRT EP not enabled: {session.get_providers()}")

inputs = session.get_inputs()
for i in inputs:
    print("Input:", i.name, i.shape, i.type)

# 按你的模型输入构造 dummy input
# 你的输入是:
# input_ids ['batch_size', 'seq_len'] tensor(int64)
# attention_mask ['batch_size', 'seq_len'] tensor(int64)

batch_size = 1
seq_len = 16

feed = {
    "input_ids": np.ones((batch_size, seq_len), dtype=np.int64),
    "attention_mask": np.ones((batch_size, seq_len), dtype=np.int64),
}

print("Running inference once...")
t0 = time.perf_counter()
outputs = session.run(None, feed)
t1 = time.perf_counter()

print("Inference sec:", t1 - t0)
print("Output count:", len(outputs))
for idx, out in enumerate(outputs):
    print("Output", idx, out.shape, out.dtype)

print("Cache files:")
for root, dirs, files in os.walk(cache_path):
    for f in files:
        print(os.path.join(root, f))
