import argparse
import csv
import math
import os
import platform
import subprocess
import time
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F

#系统命令运行
def run_cmd(cmd):
    try:
        return subprocess.check_output(
            cmd, shell=True, text=True, stderr=subprocess.STDOUT
        ).strip()
    except Exception as e:
        return f"ERROR: {e}"

#GPU同步
def synchronize():
    if torch.cuda.is_available():
        torch.cuda.synchronize()

#环境报告
def write_environment(output_path="environment.md"):
    lines = []
    lines.append("# Environment Report")
    lines.append(f"- Time: {datetime.now()}\n")
    lines.append(f"- Platform: {platform.platform()}\n")
    lines.append(f"- Python: {platform.python_version()}\n")
    lines.append(f"- PyTorch: {torch.__version__}\n")
    lines.append(f"- torch.version.cuda: {torch.version.cuda}\n")
    lines.append(f"- CUDA available: {torch.cuda.is_available()}\n")

    if torch.cuda.is_available():
        lines.append(f"- GPU count: {torch.cuda.device_count()}\n")
        lines.append(f"- GPU name: {torch.cuda.get_device_name(0)}\n")
        props = torch.cuda.get_device_properties(0)
        lines.append(f"- GPU total memory: {props.total_memory / 1024 ** 3:.2f} GB")
        lines.append(f"- Compute capability: {props.major}.{props.minor}\n")
        lines.append(f"- cuDNN available: {torch.backends.cudnn.is_available()}\n")
        lines.append(f"- cuDNN version: {torch.backends.cudnn.version()}\n")

    lines.append("\n## nvcc --version")
    lines.append("```text" + run_cmd("nvcc --version") + "\n```\n")

    lines.append("\n## nvidia-smi")
    lines.append("```text" + run_cmd("nvidia-smi") + "\n```\n")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

#自注意力机制
class TinySelfAttention(nn.Module):
    def __init__(self, hidden_size, num_heads):
        super().__init__()
        assert hidden_size % num_heads == 0 # 确保可以整除

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads  # 每个头的维度
        # 四个线性层：Query、Key、Value、Output
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.o_proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, x, use_causal_mask=True):
        # x: [B, T, C]
        # B = batch_size (批次大小)
        # T = sequence_length (序列长度，即词的数量)
        # C = hidden_size (隐藏层维度，即每个词的向量长度)
        # x: [B, T, C]
        B, T, C = x.shape
        # 1. 通过线性层得到Q、K、V
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        # 2. 重塑形状，分成多个头
        # 把512维向量拆成8个64维的向量
        # 就像把一个人的视角拆成8个不同的角度来观察
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        # 3. 计算注意力分数
        # scores: [B, H, T, T]
        # 每个词对其他所有词的注意力分数：对于每个句子的每个头，计算10个词两两之间的相关性
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # 因果掩码：确保模型只能看到前面的词，不能看到未来的词
        # 在生成文本时，模型预测第5个词时，只能看到前4个词
        if use_causal_mask:
            mask = torch.triu(
                torch.ones(T, T, device=x.device, dtype=torch.bool),
                diagonal=1,
            )
            scores = scores.masked_fill(mask, float("-inf")) #看不到的地方置为负无穷，softmax后变成0

        attn = F.softmax(scores, dim=-1) # 每个位置的分数转换成0-1之间的概率
        # attn: [4, 8, 10, 10]  # 注意力权重
        # v: [4, 8, 10, 64]      # Value向量
        # 意思是：对于每个词，用注意力权重对所有词的Value进行加权求和
        # 得到一个新的向量，包含了上下文信息
        out = torch.matmul(attn, v)  # [4, 8, 10, 64]
        out = out.transpose(1, 2).contiguous().view(B, T, C)# 重塑回原始形状
        out = self.o_proj(out) # 通过输出投影层
        return out

#解码器
class TinyDecoderBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, mlp_ratio=4):
        super().__init__()
        self.ln1 = nn.LayerNorm(hidden_size) # 层归一化1
        self.attn = TinySelfAttention(hidden_size, num_heads) # 自注意力
        self.ln2 = nn.LayerNorm(hidden_size)
        # 前馈神经网络（MLP）
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * mlp_ratio),# 升维：让模型有更多空间学习复杂的特征
            nn.GELU(),# 激活函数，引入非线性
            nn.Linear(hidden_size * mlp_ratio, hidden_size),# 降维：压缩回原始维度
        )

    def forward(self, x):
        # 残差连接 + 自注意力
        x = x + self.attn(self.ln1(x), use_causal_mask=True)
        # 残差连接 + 前馈网络
        x = x + self.mlp(self.ln2(x))
        return x

#完整的Transformer模型
class TinyDecoderOnlyTransformer(nn.Module):
    def __init__(
        self,
        vocab_size=32000,  # 词汇表大小
        max_seq_len=1024,# 最大序列长度
        hidden_size=512,# 隐藏层维度
        num_layers=6,# 层数
        num_heads=8,# 头数
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        # 词嵌入层：把词的编号转换成向量
        # 作用：把词的编号转换成向量
        # 例如：假设 "猫" 的编号是 1234
        # token_emb(1234) -> [0.1, -0.3, 0.5, ..., 0.2]  (512维向量)
        # 词汇表：包含所有可能的词
        # 例如：vocab_size=32000 表示有32000个不同的词
        self.token_emb = nn.Embedding(vocab_size, hidden_size)
        # 位置编码：告诉模型词的位置信息（max_seq_len包含了位置信息）
        self.pos_emb = nn.Embedding(max_seq_len, hidden_size)
        # 多个Decoder Block堆叠
        self.blocks = nn.ModuleList(
            [
                TinyDecoderBlock(hidden_size, num_heads)
                for _ in range(num_layers)
            ]
        )
        # 最后的层归一化
        self.ln_f = nn.LayerNorm(hidden_size)
        # LM head 语言模型头 
        # 作用：预测下一个词
        # 输入：[4, 10, 512]  (4个句子，每个10个词，每个词512维)
        # 输出：[4, 10, 32000] (4个句子，每个10个词，每个词对应32000个词的概率)
        # 例如：对于某个位置，输出可能是：
        # [0.001, 0.002, 0.001, ..., 0.8, ..., 0.001]
        # 第2500个位置的概率是0.8，对应词"猫"
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids):
        # input_ids: [B, T]
        # 例如: [4, 10] 表示4个句子，每个句子10个词
        # 每个词用一个整数编号表示
        B, T = input_ids.shape
        assert T <= self.max_seq_len# 确保不超过最大长度
        # 生成位置索引
        # 例如: T=10, pos = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]]
        pos = torch.arange(0, T, device=input_ids.device).unsqueeze(0)
        # 词嵌入（词语语义） + 位置编码（位置语义）
        x = self.token_emb(input_ids) + self.pos_emb(pos)
        # 通过所有层# 形状仍然是 [4, 10, 512]
        for block in self.blocks:
            x = block(x)
        # 最后的层归一化
        x = self.ln_f(x)
        # 语言模型头，得到词汇表概率,形状: [4, 10, 32000]
        logits = self.lm_head(x)
        return logits


@torch.no_grad()
def greedy_decode_no_cache(model, input_ids, max_new_tokens):
    # Naive decode: every step recomputes the full sequence.
    # @torch.no_grad(): 不计算梯度，节省内存和计算
    # 用于推理（inference），不是训练
    generated = input_ids # [B, T]
    # 生成max_new_tokens个新词:比如从我爱》》变成我爱吃苹果
    for _ in range(max_new_tokens):
        # 每次都重新计算整个序列
        logits = model(generated)
        # 取最后一个位置的logits
        next_token_logits = logits[:, -1, :]
        # 贪婪选择：选概率最大的词
        next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
        # 拼接到已生成的序列
        generated = torch.cat([generated, next_token], dim=1)

    return generated


def benchmark_prefill(model, input_ids, warmup, repeat):
    # Prefill：一次性处理整个输入序列
    # 例如：输入"我爱"，模型一次性计算这两个词的表示

    # Warmup：预热，让GPU进入状态，GPU刚开始可能没完全启动
    for _ in range(warmup):
        _ = model(input_ids)
        synchronize()

    latencies = []
    # Repeat：多次测试取平均
    for _ in range(repeat):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats() # 重置内存统计

        synchronize()
        t0 = time.perf_counter()# 记录开始时间
        _ = model(input_ids)
        synchronize()
        t1 = time.perf_counter() # 记录结束时间

        latencies.append(t1 - t0)

    return sum(latencies) / len(latencies)


def benchmark_decode_no_cache(model, input_ids, max_new_tokens, warmup, repeat):
    # Decode：逐个生成新词
    
    # Warmup
    for _ in range(warmup):
        _ = greedy_decode_no_cache(model, input_ids, max_new_tokens)
        synchronize()

    latencies = []
    peak_allocated = []# 峰值已分配内存
    peak_reserved = [] # 峰值预留内存

    for _ in range(repeat):
        if torch.cuda.is_available():
            torch.cuda.empty_cache() # 清空缓存
            torch.cuda.reset_peak_memory_stats() # 重置内存统计

        synchronize()
        t0 = time.perf_counter()
        output = greedy_decode_no_cache(model, input_ids, max_new_tokens)
        synchronize()
        t1 = time.perf_counter()

        latency = t1 - t0
        latencies.append(latency)

        if torch.cuda.is_available():
            peak_allocated.append(torch.cuda.max_memory_allocated() / 1024 / 1024)
            peak_reserved.append(torch.cuda.max_memory_reserved() / 1024 / 1024)
        else:
            peak_allocated.append(0.0)
            peak_reserved.append(0.0)

    avg_latency = sum(latencies) / len(latencies)
    total_generated_tokens = input_ids.shape[0] * max_new_tokens
    tokens_per_s = total_generated_tokens / avg_latency # 每秒生成多少个词
    tpot = avg_latency / total_generated_tokens# 每个词平均耗时

    return {
        "decode_latency_s": avg_latency,
        "tokens_per_s": tokens_per_s,
        "tpot_s_per_token": tpot,
        "peak_mem_allocated_mb": sum(peak_allocated) / len(peak_allocated),
        "peak_mem_reserved_mb": sum(peak_reserved) / len(peak_reserved),
        "output_shape": list(output.shape),
    }
    # 输入: "我爱" (batch_size=1, seq_len=2)
    # max_new_tokens=16
    # 生成: "我爱吃苹果苹果苹果苹果苹果苹果苹果苹果苹果苹果"

    # 如果耗时0.5秒：
    # tokens_per_s = 16 / 0.5 = 32 tokens/s
    # tpot = 0.5 / 16 = 0.03125 s/token = 31.25 ms/token


def write_csv(results, path):
    os.makedirs(os.path.dirname(path), exist_ok=True) # 创建文件夹
    fieldnames = list(results[0].keys())  # 获取列名

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader() # 写入表头
        writer.writerows(results) # 写入所有行
#   例子：
# dtype,batch_size,seq_len,max_new_tokens,prefill_latency_s,decode_latency_s,tokens_per_s,tpot_s_per_token,peak_mem_allocated_mb,peak_mem_reserved_mb,output_shape
# fp16,1,32,16,0.00123,0.12345,129.60,0.0077,1234.5,1567.8,[1, 48]
# fp16,2,32,16,0.00234,0.23456,136.43,0.0073,2345.6,2678.9,[2, 48]
# fp16,4,32,16,0.00456,0.45678,140.11,0.0071,4567.8,4890.1,[4, 48]

def write_markdown_report(results, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    lines = []
    lines.append("# C1 Offline Tiny Transformer CUDA Baseline Report")
    lines.append(f"- Time: {datetime.now()}\n")
    lines.append("- Model: randomly initialized decoder-only tiny transformer")
    lines.append("- Note: This benchmark does not require internet or Hugging Face model download.\n")

    lines.append("\n## Results")
    headers = [
        "dtype",
        "batch",
        "seq_len",
        "new_tokens",
        "prefill_ms",
        "decode_latency_s",
        "tokens/s",
        "TPOT_ms",
        "peak_alloc_MB",
        "peak_reserved_MB",
    ]

    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")

    for r in results:
        lines.append(
            "| "
            + " | ".join(
                [
                    r["dtype"],
                    str(r["batch_size"]),
                    str(r["seq_len"]),
                    str(r["max_new_tokens"]),
                    f"{r['prefill_latency_s'] * 1000:.2f}",
                    f"{r['decode_latency_s']:.4f}",
                    f"{r['tokens_per_s']:.2f}",
                    f"{r['tpot_s_per_token'] * 1000:.2f}",
                    f"{r['peak_mem_allocated_mb']:.1f}",
                    f"{r['peak_mem_reserved_mb']:.1f}",
                ]
            )
            + " |"
        )

    lines.append("\n## C1 Initial Observations To Fill")
    lines.append("1. Prefill latency should grow with sequence length because attention cost is O(T^2).\n")
    lines.append("2. No-cache decode recomputes the full sequence every token, so it becomes slower as output length grows.\n")
    lines.append("3. FP16 should reduce memory usage and may improve throughput on Tensor Core capable GPUs.\n")
    lines.append("4. This offline baseline will be compared later with KV-cache decode in C3.\n")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    # 1. 解析命令行参数
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtype", type=str, default="fp16", choices=["fp32", "fp16"])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--seq-lens", type=int, nargs="+", default=[32, 64, 128])
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=3)

    parser.add_argument("--vocab-size", type=int, default=32000)
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--hidden-size", type=int, default=384)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=6)

    parser.add_argument("--out-dir", type=str, default="benchmarks/results")

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    device = "cuda"
    torch.manual_seed(0)# 固定随机种子，保证结果可复现

    write_environment("environment.md")

    dtype = torch.float16 if args.dtype == "fp16" else torch.float32

    print("Building TinyDecoderOnlyTransformer")
    print(
        f"hidden={args.hidden_size}, layers={args.num_layers}, "
        f"heads={args.num_heads}, dtype={args.dtype}"
    )
    # 5. 创建模型
    model = TinyDecoderOnlyTransformer(
        vocab_size=args.vocab_size,
        max_seq_len=args.max_seq_len,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
    ).to(device=device, dtype=dtype)

    model.eval()# 切换到评估模式（不计算梯度）

    results = []
    # 6. 遍历所有配置进行测试
    for batch_size in args.batch_sizes:
        for seq_len in args.seq_lens:
            if seq_len + args.max_new_tokens > args.max_seq_len:
                print(f"Skip seq_len={seq_len}: exceeds max_seq_len after decode")
                continue

            print(f"Benchmark batch={batch_size}, seq_len={seq_len}")
             # 生成随机输入
            input_ids = torch.randint(
                low=0,
                high=args.vocab_size,
                size=(batch_size, seq_len),
                device=device,
                dtype=torch.long,
            )

            try:
                # 测试Prefill阶段
                prefill_latency = benchmark_prefill(
                    model=model,
                    input_ids=input_ids,
                    warmup=args.warmup,
                    repeat=args.repeat,
                )
                # 测试Decode阶段
                decode_result = benchmark_decode_no_cache(
                    model=model,
                    input_ids=input_ids,
                    max_new_tokens=args.max_new_tokens,
                    warmup=args.warmup,
                    repeat=args.repeat,
                )

                row = {
                    "dtype": args.dtype,
                    "batch_size": batch_size,
                    "seq_len": seq_len,
                    "max_new_tokens": args.max_new_tokens,
                    "prefill_latency_s": prefill_latency,
                    **decode_result,
                }

                print(row)
                results.append(row)

            except torch.cuda.OutOfMemoryError: #出错了一般是 OOM
                print(f"OOM: batch={batch_size}, seq_len={seq_len}")
                torch.cuda.empty_cache()

    if results:
        csv_path = os.path.join(args.out_dir, "tiny_transformer_cuda_baseline.csv")
        md_path = "benchmarks/benchmark_report.md"

        write_csv(results, csv_path)
        write_markdown_report(results, md_path)

        print(f"Saved CSV: {csv_path}")
        print(f"Saved report: {md_path}")
    else:
        print("No successful benchmark results.")


if __name__ == "__main__":
    main()
#1 . Transformer架构：输入 -> Embedding -> 多个Decoder Block -> LM Head -> 输出
#2 . Prefill vs Decode
# Prefill：一次性处理输入序列
# Decode：逐个生成新词（无缓存版本效率低）
#3 . 性能指标
# 延迟（Latency）：处理时间
# 吞吐量（Throughput）：每秒处理多少词
# 内存占用（Memory）：显存使用