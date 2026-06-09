import os
import json
import numpy as np
import onnxruntime as ort


model_path = "quantization/results/last_token_output_scaling/distilgpt2_forward_fp16_last_logits.onnx"
cache_path = os.path.abspath("quantization/results/c7_deployment_optimization/trt_cache")

os.makedirs(cache_path, exist_ok=True)

sess_options = ort.SessionOptions()
sess_options.enable_profiling = True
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

session = ort.InferenceSession(
    model_path,
    sess_options=sess_options,
    providers=providers,
)

print("Session providers:", session.get_providers())
print("Provider options:", session.get_provider_options())

feed = {
    "input_ids": np.ones((1, 16), dtype=np.int64),
    "attention_mask": np.ones((1, 16), dtype=np.int64),
}

session.run(None, feed)

profile_file = session.end_profiling()
print("Profile file:", profile_file)

with open(profile_file, "r") as f:
    events = json.load(f)

provider_count = {}

for e in events:
    args = e.get("args", {})
    provider = args.get("provider")
    if provider:
        provider_count[provider] = provider_count.get(provider, 0) + 1

print("Provider op counts:")
for k, v in provider_count.items():
    print(k, v)
