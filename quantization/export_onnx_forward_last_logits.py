#!/usr/bin/env python3
import argparse
import os

import onnx
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
# basic版本:
# 原始 full logits 路径：
# [B, S] input_ids
#   -> transformer
# [B, S, hidden]
#   -> lm_head
# [B, S, vocab]
#   -> 输出整个 logits

# 优化后的 last-token logits 路径：
# [B, S] input_ids
#   -> transformer
# [B, S, hidden]
#   -> 只取最后一个 token hidden
# [B, hidden]
#   -> lm_head
# [B, vocab]
#   -> 只输出最后一个 token logits

class CausalLMLastLogitsWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        """
        Optimized last-token logits path:

        input_ids:      [B, S]
        attention_mask: [B, S]

        transformer output:
            hidden_states: [B, S, H]

        then:
            last_hidden: [B, H]
            last_logits: [B, vocab]
        """

        # For GPT2 / DistilGPT2 style models.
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


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="./hf_models/distilgpt2")
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--precision", type=str, choices=["fp16", "fp32"], default="fp32")
    parser.add_argument("--max-length", type=int, default=32)
    parser.add_argument("--opset", type=int, default=18)
    return parser.parse_args()


def resolve_dtype(precision: str, device: str):
    if precision == "fp16":
        if device != "cuda":
            raise ValueError("fp16 export is only supported when CUDA is available.")
        return torch.float16
    elif precision == "fp32":
        return torch.float32
    else:
        raise ValueError(f"Unsupported precision: {precision}")


def main():
    args = parse_args()

    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    device = get_device()
    model_dtype = resolve_dtype(args.precision, device)

    print(f"[INFO] Device: {device}")
    print(f"[INFO] Precision: {args.precision}")
    print(f"[INFO] Model dtype: {model_dtype}")
    print("[INFO] Export mode: last-token logits only")
    print("[INFO] Output shape will be: [batch_size, vocab_size]")

    print(f"[INFO] Loading tokenizer from: {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"[INFO] Loading model from: {args.model_path}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=model_dtype,
        local_files_only=True,
    )

    model.config.use_cache = False
    if hasattr(model.config, "_attn_implementation"):
        model.config._attn_implementation = "eager"

    model.eval()
    model.to(device)

    wrapped_model = CausalLMLastLogitsWrapper(model).to(device)
    wrapped_model.eval()

    dummy_text = "Hello, I am exporting this model to ONNX."
    encoded = tokenizer(
        dummy_text,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=args.max_length,
    )

    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    print(f"[INFO] Dummy input_ids shape: {tuple(input_ids.shape)}")
    print(f"[INFO] Dummy attention_mask shape: {tuple(attention_mask.shape)}")

    with torch.no_grad():
        test_output = wrapped_model(input_ids, attention_mask)
        print(f"[INFO] Test output shape before export: {tuple(test_output.shape)}")

    print("[INFO] Exporting to ONNX...")
    with torch.no_grad():
        torch.onnx.export(
            wrapped_model,
            (input_ids, attention_mask),
            args.output,
            input_names=["input_ids", "attention_mask"],
            output_names=["last_logits"],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "seq_len"},
                "attention_mask": {0: "batch_size", 1: "seq_len"},
                "last_logits": {0: "batch_size"},
            },
            opset_version=args.opset,
            do_constant_folding=True,
            dynamo=False,
        )

    print(f"[INFO] ONNX file saved to: {args.output}")

    print("[INFO] Checking ONNX model...")
    model_onnx = onnx.load(args.output)
    onnx.checker.check_model(model_onnx)
    print("[INFO] ONNX model check passed.")

    print("[INFO] ONNX graph outputs:")
    for output in model_onnx.graph.output:
        dims = []
        for dim in output.type.tensor_type.shape.dim:
            if dim.dim_param:
                dims.append(dim.dim_param)
            elif dim.dim_value:
                dims.append(dim.dim_value)
            else:
                dims.append("?")
        print(f"  - {output.name}: {dims}")


if __name__ == "__main__":
    main()
