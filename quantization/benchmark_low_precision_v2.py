import copy
import time
import math
import torch
import torch.nn as nn

def has_cuda():
    return torch.cuda.is_available()

def supports_bf16():
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return major >= 8
#极简版的神经网络模型，用来模拟大模型（如LLM）的计算
class ToyMLP(nn.Module):
    def __init__(self, in_dim=4096, hidden_dim=4096, out_dim=4096, layers=3):
        super().__init__()
        modules = []
        dim = in_dim
        for _ in range(layers - 1):
            modules.append(nn.Linear(dim, hidden_dim))
            modules.append(nn.ReLU())
            dim = hidden_dim
        modules.append(nn.Linear(dim, out_dim))
        self.net = nn.Sequential(*modules)

    def forward(self, x):
        return self.net(x)

def benchmark_gpu(model, x, warmup=20, iters=100):
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):#预热 (Warmup)：先跑20次，把显卡“烧热”，避免第一次运行有缓存加载等杂音干扰
            _ = model(x)
        torch.cuda.synchronize()

        start = time.perf_counter()
        for _ in range(iters):#正式计时：跑100次，掐秒表计算平均耗时。
            _ = model(x)
        torch.cuda.synchronize() #同步 (Synchronize)：强制CPU等待GPU，确保GPU算完了再看时间，否则时间会不准。
        end = time.perf_counter()
    return (end - start) * 1000.0 / iters

def max_abs_diff(a, b):
    return (a - b).abs().max().item()

def mean_abs_diff(a, b):
    return (a - b).abs().mean().item()

def relative_l2_error(a, b):
    num = torch.norm(a - b).item()
    den = torch.norm(a).item() + 1e-12
    return num / den

def count_parameters(model):
    return sum(p.numel() for p in model.parameters())

def estimate_param_size_mb(num_params, bits_per_param):
    return num_params * bits_per_param / 8 / 1024 / 1024
#量化模拟核心 (硬核部分)
def quantize_tensor_symmetric(x, num_bits=8):
    """
    Per-tensor symmetric quantization.
    Returns dequantized tensor and scale.
    """
    assert num_bits in (8, 4)
    qmax = 2 ** (num_bits - 1) - 1  # 127 for int8, 7 for int4
    max_abs = x.abs().max().item()

    if max_abs < 1e-12:
        scale = 1.0
        q = torch.zeros_like(x)
        return q, scale

    scale = max_abs / qmax #算法：量化值 = 原值 / 缩放因子。代码里的 qmax 是最大量化值（INT8是127，INT4是7）
    q = torch.round(x / scale).clamp(-qmax, qmax)
    dq = q * scale
    return dq, scale

def make_weight_only_quantized_copy(model, num_bits=8):
    """
    Create a float model whose Linear weights are replaced by
    quantize->dequantize simulated weights.
    Bias stays in FP32.
    动作：复制原模型，把里面的权重矩阵“压扁”成INT8/INT4，但偏置（Bias）保持FP32
    """
    q_model = copy.deepcopy(model).cpu().eval()
    scales = []

    with torch.no_grad():
        for module in q_model.modules():
            if isinstance(module, nn.Linear):
                dq_w, scale = quantize_tensor_symmetric(module.weight.data.float(), num_bits=num_bits)
                module.weight.data.copy_(dq_w.to(module.weight.data.dtype))
                scales.append(scale)
    return q_model, scales

def run_gpu_precision_benchmark():
    print("=== Part A: Real GPU Inference Benchmark ===")
    if not has_cuda():
        print("CUDA not available; cannot run GPU FP32/FP16/BF16 benchmark.")
        return None

    device = "cuda"
    batch = 32
    in_dim = 4096
    hidden_dim = 4096
    out_dim = 4096
    layers = 3

    print("Device:", torch.cuda.get_device_name(0))
    print(f"Model shape: batch={batch}, in={in_dim}, hidden={hidden_dim}, out={out_dim}, layers={layers}")

    base_model = ToyMLP(in_dim, hidden_dim, out_dim, layers).to(device).eval()
    x_fp32 = torch.randn(batch, in_dim, device=device, dtype=torch.float32)

    with torch.no_grad():
        y_fp32 = base_model(x_fp32).float()
    fp32_ms = benchmark_gpu(base_model, x_fp32)
    print(f"FP32 avg latency: {fp32_ms:.4f} ms")

    # FP16
    model_fp16 = copy.deepcopy(base_model).half().to(device).eval()
    x_fp16 = x_fp32.half()# 1. 模型转 FP16：使用 .half() 方法
    with torch.no_grad():
        y_fp16 = model_fp16(x_fp16).float()
    fp16_ms = benchmark_gpu(model_fp16, x_fp16)
    fp16_max = max_abs_diff(y_fp32, y_fp16)
    fp16_mean = mean_abs_diff(y_fp32, y_fp16)
    fp16_rel = relative_l2_error(y_fp32, y_fp16)
    print(
        f"FP16 avg latency: {fp16_ms:.4f} ms | "
        f"speedup vs FP32: {fp32_ms / fp16_ms:.3f}x | "
        f"max abs diff: {fp16_max:.6e} | mean abs diff: {fp16_mean:.6e} | rel L2 err: {fp16_rel:.6e}"
    )

    bf16_result = None
    if supports_bf16():
        model_bf16 = copy.deepcopy(base_model).to(device=device, dtype=torch.bfloat16).eval()
        x_bf16 = x_fp32.to(dtype=torch.bfloat16)
        with torch.no_grad():
            y_bf16 = model_bf16(x_bf16).float()
        bf16_ms = benchmark_gpu(model_bf16, x_bf16)
        bf16_max = max_abs_diff(y_fp32, y_bf16)
        bf16_mean = mean_abs_diff(y_fp32, y_bf16)
        bf16_rel = relative_l2_error(y_fp32, y_bf16)
        print(
            f"BF16 avg latency: {bf16_ms:.4f} ms | "
            f"speedup vs FP32: {fp32_ms / bf16_ms:.3f}x | "
            f"max abs diff: {bf16_max:.6e} | mean abs diff: {bf16_mean:.6e} | rel L2 err: {bf16_rel:.6e}"
        )
        bf16_result = (bf16_ms, bf16_max, bf16_mean, bf16_rel)
    else:
        print("BF16 not supported on this GPU; skipping BF16 benchmark.")

    return {
        "batch": batch,
        "in_dim": in_dim,
        "hidden_dim": hidden_dim,
        "out_dim": out_dim,
        "layers": layers,
        "fp32_ms": fp32_ms,
        "fp16_ms": fp16_ms,
        "fp16_speedup": fp32_ms / fp16_ms,
        "bf16_result": bf16_result,
        "model": base_model.cpu().eval(),
        "x_cpu": x_fp32.cpu(),
        "y_fp32_cpu": y_fp32.cpu(),
    }

def run_quantization_simulation(base_model_cpu, x_cpu, y_fp32_cpu):
    print("\n=== Part B: INT8 / INT4 Weight-Only Quantization Simulation ===")

    num_params = count_parameters(base_model_cpu)
    print(f"Total parameters: {num_params}")

    fp32_mb = estimate_param_size_mb(num_params, 32)
    fp16_mb = estimate_param_size_mb(num_params, 16)
    bf16_mb = estimate_param_size_mb(num_params, 16)
    int8_mb = estimate_param_size_mb(num_params, 8)
    int4_mb = estimate_param_size_mb(num_params, 4)

    print("Estimated parameter storage:")
    print(f"  FP32: {fp32_mb:.2f} MB")
    print(f"  FP16: {fp16_mb:.2f} MB")
    print(f"  BF16: {bf16_mb:.2f} MB")
    print(f"  INT8: {int8_mb:.2f} MB")
    print(f"  INT4: {int4_mb:.2f} MB")

    # INT8 simulated
    model_int8, scales8 = make_weight_only_quantized_copy(base_model_cpu, num_bits=8)
    with torch.no_grad():
        y_int8 = model_int8(x_cpu.float()).float()
    int8_max = max_abs_diff(y_fp32_cpu, y_int8)
    int8_mean = mean_abs_diff(y_fp32_cpu, y_int8)
    int8_rel = relative_l2_error(y_fp32_cpu, y_int8)

    print(
        f"INT8(weight-only simulated) | "
        f"max abs diff: {int8_max:.6e} | mean abs diff: {int8_mean:.6e} | rel L2 err: {int8_rel:.6e}"
    )

    # INT4 simulated
    model_int4, scales4 = make_weight_only_quantized_copy(base_model_cpu, num_bits=4)
    with torch.no_grad():
        y_int4 = model_int4(x_cpu.float()).float()
    int4_max = max_abs_diff(y_fp32_cpu, y_int4)
    int4_mean = mean_abs_diff(y_fp32_cpu, y_int4)
    int4_rel = relative_l2_error(y_fp32_cpu, y_int4)

    print(
        f"INT4(weight-only simulated) | "
        f"max abs diff: {int4_max:.6e} | mean abs diff: {int4_mean:.6e} | rel L2 err: {int4_rel:.6e}"
    )

    print("\nStorage reduction vs FP32:")
    print(f"  FP16/BF16: ~{fp32_mb / fp16_mb:.2f}x smaller")
    print(f"  INT8: ~{fp32_mb / int8_mb:.2f}x smaller")
    print(f"  INT4: ~{fp32_mb / int4_mb:.2f}x smaller")

    return {
        "num_params": num_params,
        "fp32_mb": fp32_mb,
        "fp16_mb": fp16_mb,
        "bf16_mb": bf16_mb,
        "int8_mb": int8_mb,
        "int4_mb": int4_mb,
        "int8_max": int8_max,
        "int8_mean": int8_mean,
        "int8_rel": int8_rel,
        "int4_max": int4_max,
        "int4_mean": int4_mean,
        "int4_rel": int4_rel,
    }

def main():
    print("PyTorch version:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("CUDA device:", torch.cuda.get_device_name(0))

    gpu_results = run_gpu_precision_benchmark()
    if gpu_results is None:
        return

    quant_results = run_quantization_simulation(
        gpu_results["model"],
        gpu_results["x_cpu"],
        gpu_results["y_fp32_cpu"]
    )

    print("\n=== Summary ===")
    print(f"GPU FP32 latency: {gpu_results['fp32_ms']:.4f} ms")
    print(f"GPU FP16 latency: {gpu_results['fp16_ms']:.4f} ms | speedup: {gpu_results['fp16_speedup']:.3f}x")
    if gpu_results["bf16_result"] is not None:
        bf16_ms, bf16_max, bf16_mean, bf16_rel = gpu_results["bf16_result"]
        print(f"GPU BF16 latency: {bf16_ms:.4f} ms | speedup: {gpu_results['fp32_ms'] / bf16_ms:.3f}x")

    print(f"INT8 simulated rel L2 err: {quant_results['int8_rel']:.6e}")
    print(f"INT4 simulated rel L2 err: {quant_results['int4_rel']:.6e}")

if __name__ == "__main__":
    main()
