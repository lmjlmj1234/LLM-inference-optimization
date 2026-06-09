import time
import numpy as np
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
if "TensorrtExecutionProvider" not in providers:
    raise RuntimeError("TensorRTExecutionProvider is not active.")

# DistilGPT2 vocab size is 50257
batch = 4
seq = 64
vocab = 50257

input_ids = np.random.randint(0, vocab, size=(batch, seq), dtype=np.int64)
attention_mask = np.ones((batch, seq), dtype=np.int64)

feeds = {
    "input_ids": input_ids,
    "attention_mask": attention_mask,
}

# warmup
for _ in range(5):
    y = sess.run(None, feeds)

print("output count:", len(y))
print("output[0].shape:", y[0].shape)
print("output[0].dtype:", y[0].dtype)
print("output[0] sample:", y[0].reshape(-1)[:8])

# benchmark
iters = 50
t0 = time.perf_counter()
for _ in range(iters):
    y = sess.run(None, feeds)
t1 = time.perf_counter()

lat_ms = (t1 - t0) * 1000.0 / iters
print(f"latency_ms_avg: {lat_ms:.3f}")
print("TRT INT8 inference test passed.")
