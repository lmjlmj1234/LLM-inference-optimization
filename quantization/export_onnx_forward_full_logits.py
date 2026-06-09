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

class CausalLMWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.logits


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

    wrapped_model = CausalLMWrapper(model).to(device)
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

    print("[INFO] Exporting to ONNX...")
    with torch.no_grad():
        torch.onnx.export(
            wrapped_model,
            (input_ids, attention_mask),
            args.output,
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "seq_len"},
                "attention_mask": {0: "batch_size", 1: "seq_len"},
                "logits": {0: "batch_size", 1: "seq_len"},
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


if __name__ == "__main__":
    main()


# #!/usr/bin/env python3
# import argparse
# import os

# import onnx
# import torch
# from transformers import AutoModelForCausalLM, AutoTokenizer
# #加载本地 Hugging Face 模型
# #导出成 ONNX
# #检查 ONNX 文件是否合法
# #完成了从“PyTorch 动态图”到“ONNX 静态图”的转换，并且处理了变长输入的问题。

# def get_device():
#     if torch.cuda.is_available():
#         return "cuda"
#     return "cpu"


# def main():
#      # 1. 参数解析：让脚本更灵活，不用每次改代码
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--model-path", type=str, default="./hf_models/distilgpt2")
#     parser.add_argument("--output", type=str, required=True)
#     parser.add_argument("--max-length", type=int, default=32)
#     parser.add_argument("--opset", type=int, default=18)
#     args = parser.parse_args()

#     os.makedirs(os.path.dirname(args.output), exist_ok=True)
#     # 2. 自动检测设备：有显卡用显卡，没显卡用 CPU
#     device = get_device()
#      # 3. 精度控制：GPU 用 FP16 (省显存)，CPU 用 FP32 (保精度)
#     torch_dtype = torch.float16 if device == "cuda" else torch.float32
#     # 4. 加载分词器和模型
#     print(f"[INFO] Loading tokenizer from: {args.model_path}")
#     tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
#     if tokenizer.pad_token is None:
#         tokenizer.pad_token = tokenizer.eos_token

#     print(f"[INFO] Loading model from: {args.model_path}")
#     model = AutoModelForCausalLM.from_pretrained(
#         args.model_path,
#         torch_dtype=torch_dtype,
#         local_files_only=True,
#     )
#     model.config.use_cache = False
#     model.eval() # ⚠️ 关键！必须切换到评估模式，关闭 Dropout
#     model.to(device)
#     # 5. 构造“假输入” (Dummy Input)
#     dummy_text = "Hello, I am exporting this model to ONNX."
#     encoded = tokenizer(
#         dummy_text,
#         return_tensors="pt",
#         padding="max_length",
#         truncation=True,
#         max_length=args.max_length,
#     )

#     input_ids = encoded["input_ids"].to(device)
#     attention_mask = encoded["attention_mask"].to(device)

#     print("[INFO] Exporting to ONNX...")
#     with torch.no_grad():# 禁止计算梯度，节省内存
#         torch.onnx.export(
#             model,
#             (input_ids,),# 把假数据喂进去
#             args.output,# 输出文件名
#             kwargs={"attention_mask": attention_mask},
#             input_names=["input_ids", "attention_mask"], # 给输入节点起名字
#             output_names=["logits"],# 给输出节点起名字
#             dynamic_axes={ # ⭐ 最关键的部分：动态轴
#                 "input_ids": {0: "batch_size", 1: "seq_len"},
#                 "attention_mask": {0: "batch_size", 1: "seq_len"},
#                 "logits": {0: "batch_size", 1: "seq_len"},
#             },

#         # dynamic_axes：这是大模型导出的命门。
#         #如果不写这个，ONNX 模型就会变成“死脑筋”，只能处理长度为 32 的句子。如果输入长度是 33，就会报错。
#         #加上这个配置，就是告诉 ONNX：“嘿，第 0 维（批次大小）和第 1 维（句子长度）是可以变化的，别写死。”


#             opset_version=args.opset,# 算子版本，17 比较新，兼容性好；版本越高，支持的算子越多
#             do_constant_folding=True, # 优化：把固定的计算提前算好
#             dynamo=False,   # 关键
#         )

#     print(f"[INFO] ONNX file saved to: {args.output}")

#     print("[INFO] Checking ONNX model...")
#     model_onnx = onnx.load(args.output)# 加载刚才生成的文件
#     onnx.checker.check_model(model_onnx)# 检查文件结构是否完整，算子是否合法
#     print("[INFO] ONNX model check passed.")


# if __name__ == "__main__":
#     main()
