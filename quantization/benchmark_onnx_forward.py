#!/usr/bin/env python3
import argparse
import json
import os
import time
from typing import List

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


# ============================================================
# Benchmark 目标
# ============================================================
#
# 这个脚本支持两类 ONNX 输出：
#
# 1. full_logits:
#      输出名: logits
#      shape: [B, S, vocab]
#
# 2. last_logits:
#      输出名: last_logits
#      shape: [B, vocab]
#
# 对于 I/O Binding 路径，支持更接近服务端真实情况的计时方式：
#
#   - GPU input buffer 分配：计时器外
#   - GPU output buffer 分配：计时器外
#   - 每轮 CPU -> GPU input copy：可选计入
#   - ONNX Runtime GPU compute：计入
#   - GPU -> CPU output copy：可选计入
#
# 三种常用模式：
#
# compute-only:
#   --use-io-binding
#
# compute + output copy:
#   --use-io-binding
#   --include-output-copy-in-latency
#
# server-realistic:
#   --use-io-binding
#   --include-input-copy-in-latency
#   --include-output-copy-in-latency
# ============================================================


class CausalLMWrapper(torch.nn.Module):
    """
    PyTorch reference wrapper.

    output_mode="full_logits":
        return [B, S, vocab]

    output_mode="last_logits":
        return [B, vocab]

    注意：
    last_logits 这里也采用和 export_onnx_forward.py 一致的优化路径：
        [B, S, hidden] -> 取最后一个 hidden -> [B, hidden] -> lm_head -> [B, vocab]

    而不是：
        outputs.logits[:, -1, :]

    这样 PyTorch reference 和 ONNX 导出逻辑保持一致。
    """

    def __init__(self, model, output_mode: str):
        super().__init__()
        self.model = model
        self.output_mode = output_mode

    def forward(self, input_ids, attention_mask):
        if self.output_mode == "full_logits":
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                return_dict=True,
            )
            return outputs.logits

        if self.output_mode == "last_logits":
            transformer_outputs = self.model.transformer(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                return_dict=True,
            )

            hidden_states = transformer_outputs.last_hidden_state  # [B, S, H]
            last_hidden = hidden_states[:, -1, :]                  # [B, H]
            last_logits = self.model.lm_head(last_hidden)          # [B, vocab]
            return last_logits

        raise ValueError(f"Unsupported output_mode: {self.output_mode}")


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--onnx-path", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)

    parser.add_argument("--precision", type=str, choices=["fp32", "fp16"], default="fp32")
    parser.add_argument("--prompt", type=str, default="Hello, I am testing ONNX Runtime inference.")

    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=32)

    parser.add_argument("--warmup-runs", type=int, default=5)
    parser.add_argument("--test-runs", type=int, default=20)

    parser.add_argument(
        "--provider",
        type=str,
        choices=["cpu", "cuda", "tensorrt"],
        default="cuda",
        help="Execution provider to use for ONNX Runtime.",
    )

    parser.add_argument(
        "--graph-opt-level",
        type=str,
        choices=["disable", "basic", "extended", "all"],
        default="all",
        help="ONNX Runtime graph optimization level.",
    )

    parser.add_argument(
        "--use-io-binding",
        action="store_true",
        help="Use ONNX Runtime I/O binding. Mainly useful for CUDA/TensorRT providers.",
    )

    parser.add_argument(
        "--output-mode",
        type=str,
        choices=["full_logits", "last_logits"],
        default="last_logits",
        help=(
            "ONNX output mode. "
            "full_logits means output [B, S, vocab] with name logits. "
            "last_logits means output [B, vocab] with name last_logits."
        ),
    )

    parser.add_argument(
        "--vocab-size",
        type=int,
        default=50257,
        help="Vocabulary size. GPT2/DistilGPT2 default is 50257.",
    )

    parser.add_argument(
        "--include-input-copy-in-latency",
        action="store_true",
        help=(
            "When using I/O binding, include CPU-to-GPU input copy inside the timed region. "
            "GPU input buffers are still preallocated outside the timed region."
        ),
    )

    parser.add_argument(
        "--include-output-copy-in-latency",
        action="store_true",
        help=(
            "When using I/O binding, copy output back to CPU inside the timed region. "
            "If disabled, benchmark focuses more on device-side execution latency."
        ),
    )

    parser.add_argument(
        "--disable-torch-reference",
        action="store_true",
        help="Skip PyTorch reference comparison and only benchmark ONNX Runtime.",
    )

    return parser.parse_args()


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_torch_dtype(precision: str):
    if precision == "fp16":
        return torch.float16
    if precision == "fp32":
        return torch.float32
    raise ValueError(f"Unsupported precision: {precision}")


def get_numpy_dtype(precision: str):
    if precision == "fp16":
        return np.float16
    if precision == "fp32":
        return np.float32
    raise ValueError(f"Unsupported precision: {precision}")


def get_graph_optimization_level(level: str):
    mapping = {
        "disable": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
        "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
        "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
        "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
    }
    return mapping[level]


def get_provider_list(provider: str):
    available = ort.get_available_providers()

    if provider == "cpu":
        return ["CPUExecutionProvider"]

    if provider == "cuda":
        if "CUDAExecutionProvider" not in available:
            raise RuntimeError(
                f"CUDAExecutionProvider is not available. Available providers: {available}"
            )
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]

    if provider == "tensorrt":
        if "TensorrtExecutionProvider" not in available:
            raise RuntimeError(
                f"TensorrtExecutionProvider is not available. Available providers: {available}"
            )
        if "CUDAExecutionProvider" not in available:
            raise RuntimeError(
                f"CUDAExecutionProvider is required as fallback for TensorRT. "
                f"Available providers: {available}"
            )
        return ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]

    raise ValueError(f"Unsupported provider: {provider}")


def prepare_inputs(tokenizer, prompt: str, batch_size: int, seq_len: int):
    prompts = [prompt for _ in range(batch_size)]

    encoded = tokenizer(
        prompts,
        return_tensors="np",
        padding="max_length",
        truncation=True,
        max_length=seq_len,
    )

    input_ids = encoded["input_ids"].astype(np.int64)
    attention_mask = encoded["attention_mask"].astype(np.int64)

    return input_ids, attention_mask


def create_ort_session(args):
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = get_graph_optimization_level(args.graph_opt_level)

    providers = get_provider_list(args.provider)

    session = ort.InferenceSession(
        args.onnx_path,
        sess_options=sess_options,
        providers=providers,
    )

    return session


def load_torch_model(args, device: str):
    torch_dtype = get_torch_dtype(args.precision)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch_dtype,
        local_files_only=True,
    )

    model.config.use_cache = False
    if hasattr(model.config, "_attn_implementation"):
        model.config._attn_implementation = "eager"

    model.eval()
    model.to(device)

    wrapped_model = CausalLMWrapper(model, output_mode=args.output_mode).to(device)
    wrapped_model.eval()

    return tokenizer, wrapped_model


def get_output_spec(
    output_mode: str,
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    precision: str,
):
    """
    根据 output_mode 返回 ONNX 输出名、输出 shape、输出 dtype。

    full_logits:
        output name: logits
        shape: [B, S, vocab]

    last_logits:
        output name: last_logits
        shape: [B, vocab]
    """

    torch_dtype = get_torch_dtype(precision)
    numpy_dtype = get_numpy_dtype(precision)

    if output_mode == "full_logits":
        return {
            "name": "logits",
            "shape": (batch_size, seq_len, vocab_size),
            "torch_dtype": torch_dtype,
            "numpy_dtype": numpy_dtype,
        }

    if output_mode == "last_logits":
        return {
            "name": "last_logits",
            "shape": (batch_size, vocab_size),
            "torch_dtype": torch_dtype,
            "numpy_dtype": numpy_dtype,
        }

    raise ValueError(f"Unsupported output_mode: {output_mode}")


def benchmark_ort_sess_run(
    session,
    input_ids: np.ndarray,
    attention_mask: np.ndarray,
    warmup_runs: int,
    test_runs: int,
):
    """
    普通 session.run 路径。

    注意：
    这个路径输入是 CPU numpy，输出也是 CPU numpy。
    对 CUDA provider 来说，ORT 内部会处理 CPU/GPU 搬运。
    所以这个路径不是最可控的 GPU benchmark。

    想严格控制：
      - 分配是否计入
      - input copy 是否计入
      - output copy 是否计入

    请使用 --use-io-binding。
    """

    ort_inputs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
    }

    for _ in range(warmup_runs):
        _ = session.run(None, ort_inputs)

    latencies = []
    last_outputs = None

    for _ in range(test_runs):
        start = time.perf_counter()
        last_outputs = session.run(None, ort_inputs)
        end = time.perf_counter()
        latencies.append(end - start)

    return latencies, last_outputs[0]


def benchmark_ort_io_binding(
    session,
    input_ids: np.ndarray,
    attention_mask: np.ndarray,
    warmup_runs: int,
    test_runs: int,
    include_input_copy_in_latency: bool,
    include_output_copy_in_latency: bool,
    output_mode: str,
    precision: str,
    batch_size: int,
    seq_len: int,
    vocab_size: int,
):
    """
    I/O Binding benchmark。

    这是本脚本的核心路径。

    计时原则：

    1. GPU input buffer 分配在计时器外
       - 模拟服务启动时已经预分配好 buffer
       - 不把每次请求的 malloc/free 算进 latency

    2. GPU output buffer 分配在计时器外
       - 同上

    3. 每轮 CPU -> GPU input copy 可选计入
       - include_input_copy_in_latency=True 时计入
       - 这更接近真实服务，因为每个请求 input 不同，必须搬运

    4. ORT GPU compute 一定计入

    5. GPU -> CPU output copy 可选计入
       - include_output_copy_in_latency=True 时计入
       - 如果业务需要 CPU 侧结果，就应该计入

    典型模式：

    compute-only:
        include_input_copy_in_latency=False
        include_output_copy_in_latency=False

    compute + output copy:
        include_input_copy_in_latency=False
        include_output_copy_in_latency=True

    server-realistic:
        include_input_copy_in_latency=True
        include_output_copy_in_latency=True
    """

    providers = session.get_providers()
    if "CUDAExecutionProvider" not in providers and "TensorrtExecutionProvider" not in providers:
        raise RuntimeError("I/O binding is intended for CUDA/TensorRT providers.")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for CUDA/TensorRT I/O binding benchmark.")

    output_spec = get_output_spec(
        output_mode=output_mode,
        batch_size=batch_size,
        seq_len=seq_len,
        vocab_size=vocab_size,
        precision=precision,
    )

    output_name = output_spec["name"]
    output_shape = output_spec["shape"]
    output_torch_dtype = output_spec["torch_dtype"]
    output_numpy_dtype = output_spec["numpy_dtype"]

    # ------------------------------------------------------------
    # 1. CPU input tensor 准备
    # ------------------------------------------------------------
    # pin_memory=True 的 CPU tensor 更适合做异步 CPU -> GPU copy。
    # 这部分属于请求数据准备/服务端 buffer 准备，不放入单轮计时。
    # 真正每轮 copy 的 copy_ 操作是否计入，由 include_input_copy_in_latency 控制。
    # ------------------------------------------------------------
    input_ids_cpu = torch.from_numpy(input_ids.astype(np.int64)).pin_memory()
    attention_mask_cpu = torch.from_numpy(attention_mask.astype(np.int64)).pin_memory()

    # ------------------------------------------------------------
    # 2. GPU input buffer 预分配
    # ------------------------------------------------------------
    # 这是关键改动：
    # 不再使用 ort.OrtValue.ortvalue_from_numpy(input_ids, "cuda", 0)
    #
    # 因为 ortvalue_from_numpy(..., "cuda") 会在这里把 input 拷到 GPU，
    # 而且发生在计时器外，无法模拟每个请求都要搬 input 的真实开销。
    #
    # 现在我们显式预分配 GPU input buffer。
    # 是否每轮把 CPU input copy 到这个 GPU buffer，由参数控制。
    # ------------------------------------------------------------
    input_ids_gpu = torch.empty(
        tuple(input_ids.shape),
        dtype=torch.int64,
        device="cuda",
    )

    attention_mask_gpu = torch.empty(
        tuple(attention_mask.shape),
        dtype=torch.int64,
        device="cuda",
    )

    # 初始拷贝一次，保证 compute-only 模式下 GPU input buffer 里有有效数据。
    # 这次拷贝发生在计时器外。
    input_ids_gpu.copy_(input_ids_cpu, non_blocking=True)
    attention_mask_gpu.copy_(attention_mask_cpu, non_blocking=True)

    # ------------------------------------------------------------
    # 3. GPU output buffer 预分配
    # ------------------------------------------------------------
    # 输出 buffer 也在计时器外分配。
    #
    # full_logits:
    #     [B, S, vocab]
    #
    # last_logits:
    #     [B, vocab]
    # ------------------------------------------------------------
    output_gpu = torch.empty(
        output_shape,
        dtype=output_torch_dtype,
        device="cuda",
    )

    # ------------------------------------------------------------
    # 4. CPU output buffer 预分配
    # ------------------------------------------------------------
    # 如果 include_output_copy_in_latency=True，
    # 每轮会把 output_gpu copy 到 output_cpu。
    #
    # 但是 output_cpu 的分配本身不计入每轮 latency。
    # ------------------------------------------------------------
    output_cpu = torch.empty(
        output_shape,
        dtype=output_torch_dtype,
        device="cpu",
        pin_memory=True,
    )

    torch.cuda.synchronize()

    # ------------------------------------------------------------
    # 5. 创建 I/O Binding
    # ------------------------------------------------------------
    # 这里把 ONNX 的输入/输出名字绑定到我们预分配好的 GPU tensor 地址。
    #
    # input_ids      -> input_ids_gpu.data_ptr()
    # attention_mask -> attention_mask_gpu.data_ptr()
    # output         -> output_gpu.data_ptr()
    #
    # 绑定本身也在计时器外。
    # ------------------------------------------------------------
    io_binding = session.io_binding()

    io_binding.bind_input(
        name="input_ids",
        device_type="cuda",
        device_id=0,
        element_type=np.int64,
        shape=tuple(input_ids_gpu.shape),
        buffer_ptr=input_ids_gpu.data_ptr(),
    )

    io_binding.bind_input(
        name="attention_mask",
        device_type="cuda",
        device_id=0,
        element_type=np.int64,
        shape=tuple(attention_mask_gpu.shape),
        buffer_ptr=attention_mask_gpu.data_ptr(),
    )

    io_binding.bind_output(
        name=output_name,
        device_type="cuda",
        device_id=0,
        element_type=output_numpy_dtype,
        shape=tuple(output_gpu.shape),
        buffer_ptr=output_gpu.data_ptr(),
    )

    # ------------------------------------------------------------
    # 6. Warmup
    # ------------------------------------------------------------
    # warmup 不记录 latency，但执行逻辑和正式测试一致。
    # ------------------------------------------------------------
    for _ in range(warmup_runs):
        if include_input_copy_in_latency:
            input_ids_gpu.copy_(input_ids_cpu, non_blocking=True)
            attention_mask_gpu.copy_(attention_mask_cpu, non_blocking=True)

        session.run_with_iobinding(io_binding)

        if include_output_copy_in_latency:
            output_cpu.copy_(output_gpu, non_blocking=True)

        torch.cuda.synchronize()

    # ------------------------------------------------------------
    # 7. 正式计时
    # ------------------------------------------------------------
    # 分配不在计时内。
    #
    # 计时区域可包含：
    #   - CPU -> GPU input copy
    #   - ORT GPU compute
    #   - GPU -> CPU output copy
    # ------------------------------------------------------------
    latencies = []

    for _ in range(test_runs):
        torch.cuda.synchronize()
        start = time.perf_counter()

        # 每轮 input copy 可选计入。
        # server-realistic 模式应该打开这个选项。
        if include_input_copy_in_latency:
            input_ids_gpu.copy_(input_ids_cpu, non_blocking=True)
            attention_mask_gpu.copy_(attention_mask_cpu, non_blocking=True)

        # ONNX Runtime GPU compute，始终计入。
        session.run_with_iobinding(io_binding)

        # 每轮 output copy 可选计入。
        # 如果服务端最终要在 CPU 侧拿到 logits/token，就应该打开。
        if include_output_copy_in_latency:
            output_cpu.copy_(output_gpu, non_blocking=True)

        torch.cuda.synchronize()
        end = time.perf_counter()

        latencies.append(end - start)

    # 如果正式计时里没有 copy output，为了后面的正确性比较，
    # benchmark 结束后单独 copy 一次。这个不计入 latency。
    if not include_output_copy_in_latency:
        output_cpu.copy_(output_gpu, non_blocking=True)
        torch.cuda.synchronize()

    last_output = output_cpu.detach().cpu().numpy().astype(output_numpy_dtype, copy=True)

    return latencies, last_output


def run_torch_reference(
    model,
    input_ids_np: np.ndarray,
    attention_mask_np: np.ndarray,
    device: str,
):
    input_ids = torch.from_numpy(input_ids_np).to(device)
    attention_mask = torch.from_numpy(attention_mask_np).to(device)

    with torch.no_grad():
        if device == "cuda":
            torch.cuda.synchronize()

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)

        if device == "cuda":
            torch.cuda.synchronize()

    return outputs.detach().float().cpu().numpy()


def compare_outputs(torch_logits: np.ndarray, onnx_logits: np.ndarray):
    """
    支持两种 shape：

    full_logits:
        torch_logits: [B, S, vocab]
        onnx_logits:  [B, S, vocab]

    last_logits:
        torch_logits: [B, vocab]
        onnx_logits:  [B, vocab]
    """

    torch_logits = torch_logits.astype(np.float32)
    onnx_logits = onnx_logits.astype(np.float32)

    abs_diff = np.abs(torch_logits - onnx_logits)

    allclose = np.allclose(
        torch_logits,
        onnx_logits,
        rtol=1e-2,
        atol=1e-1,
    )

    if torch_logits.ndim == 3:
        # full_logits: [B, S, vocab]
        torch_sample = torch_logits[0, -1, :10].tolist()
        onnx_sample = onnx_logits[0, -1, :10].tolist()
        sample_desc = "batch0_last_token_first10_vocab"
    elif torch_logits.ndim == 2:
        # last_logits: [B, vocab]
        torch_sample = torch_logits[0, :10].tolist()
        onnx_sample = onnx_logits[0, :10].tolist()
        sample_desc = "batch0_first10_vocab"
    else:
        torch_sample = torch_logits.reshape(-1)[:10].tolist()
        onnx_sample = onnx_logits.reshape(-1)[:10].tolist()
        sample_desc = "flatten_first10"

    return {
        "torch_shape": list(torch_logits.shape),
        "onnx_shape": list(onnx_logits.shape),
        "max_abs_diff": float(abs_diff.max()),
        "mean_abs_diff": float(abs_diff.mean()),
        "allclose": bool(allclose),
        "sample_desc": sample_desc,
        "torch_logits_sample": torch_sample,
        "onnx_logits_sample": onnx_sample,
    }


def summarize_latency(latencies: List[float], batch_size: int):
    avg_latency = float(np.mean(latencies))
    min_latency = float(np.min(latencies))
    max_latency = float(np.max(latencies))

    throughput_samples_per_sec = float(batch_size / avg_latency)

    return {
        "avg_latency_sec": avg_latency,
        "min_latency_sec": min_latency,
        "max_latency_sec": max_latency,
        "avg_latency_ms": avg_latency * 1000.0,
        "min_latency_ms": min_latency * 1000.0,
        "max_latency_ms": max_latency * 1000.0,
        "throughput_samples_per_sec": throughput_samples_per_sec,
    }


def main():
    args = parse_args()

    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    available_providers = ort.get_available_providers()

    device = get_device()

    if args.precision == "fp16" and device != "cuda":
        raise RuntimeError("fp16 requires CUDA in this script.")

    if args.use_io_binding and args.provider == "cpu":
        raise RuntimeError("--use-io-binding requires cuda or tensorrt provider.")

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    input_ids, attention_mask = prepare_inputs(
        tokenizer=tokenizer,
        prompt=args.prompt,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
    )

    session = create_ort_session(args)

    if args.use_io_binding:
        latencies, onnx_logits = benchmark_ort_io_binding(
            session=session,
            input_ids=input_ids,
            attention_mask=attention_mask,
            warmup_runs=args.warmup_runs,
            test_runs=args.test_runs,
            include_input_copy_in_latency=args.include_input_copy_in_latency,
            include_output_copy_in_latency=args.include_output_copy_in_latency,
            output_mode=args.output_mode,
            precision=args.precision,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            vocab_size=args.vocab_size,
        )
    else:
        latencies, onnx_logits = benchmark_ort_sess_run(
            session=session,
            input_ids=input_ids,
            attention_mask=attention_mask,
            warmup_runs=args.warmup_runs,
            test_runs=args.test_runs,
        )

    latency_summary = summarize_latency(latencies, args.batch_size)

    comparison = None
    if not args.disable_torch_reference:
        _, torch_model = load_torch_model(args, device)
        torch_logits = run_torch_reference(
            model=torch_model,
            input_ids_np=input_ids,
            attention_mask_np=attention_mask,
            device=device,
        )
        comparison = compare_outputs(torch_logits, onnx_logits)

    result = {
        "framework": "onnxruntime",
        "model_path": args.model_path,
        "onnx_path": args.onnx_path,
        "precision_for_torch_reference": args.precision,
        "prompt": args.prompt,
        "batch_size": args.batch_size,
        "seq_len": args.seq_len,
        "vocab_size": args.vocab_size,
        "output_mode": args.output_mode,
        "warmup_runs": args.warmup_runs,
        "test_runs": args.test_runs,
        "torch_version": torch.__version__,
        "onnxruntime_version": ort.__version__,
        "cuda_available": torch.cuda.is_available(),
        "status": "ok",
        "available_providers": available_providers,
        "requested_provider": args.provider,
        "session_providers": session.get_providers(),
        "graph_opt_level": args.graph_opt_level,
        "use_io_binding": args.use_io_binding,
        "include_input_copy_in_latency": args.include_input_copy_in_latency,
        "include_output_copy_in_latency": args.include_output_copy_in_latency,
        **latency_summary,
        "comparison": comparison,
    }

    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
