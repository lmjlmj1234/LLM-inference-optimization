# C7: Low-Precision and Quantization Experiments

## 1. Objective

The objective of this experiment is to evaluate the impact of low-precision inference and weight quantization on model performance. Specifically, the experiment compares FP32, FP16, BF16, INT8, and INT4 inference using the same model and prompt.

The evaluation focuses on the following metrics:

- inference latency
- throughput (tokens per second)
- peak GPU memory usage
- output stability

---

## 2. Experimental Setup

### Model
- Model: `distilgpt2`
- Local path: `./hf_models/distilgpt2`

### Hardware and Software Environment
- GPU: `NVIDIA GeForce RTX 3060`
- CUDA available: `True`
- PyTorch version: `2.10.0+cu128`
- bitsandbytes version: `0.49.2`

### Benchmark Configuration
- Prompt: `Hello, I am testing low precision and quantized inference performance.`
- Max new tokens: `32`
- Warmup runs: `3`
- Test runs: `10`
- Decoding strategy: greedy decoding (`do_sample=False`)

---

## 3. Methodology

A benchmark script was implemented to test five precision modes:

- FP32
- FP16
- BF16
- INT8
- INT4

For FP32, FP16, and BF16, the model was loaded directly with the specified numerical precision. For INT8 and INT4, quantized inference was implemented using the `bitsandbytes` backend through Hugging Face Transformers.

Each configuration was tested with the same model and identical prompt. Before collecting measurements, several warmup runs were executed to reduce initialization effects. The benchmark then recorded:

- average inference latency
- minimum and maximum latency
- average throughput in tokens/sec
- peak GPU memory usage
- a sample generated output

---

## 4. Results

| Precision | Status | Avg Latency (s) | Tokens/sec | Peak Memory (MB) |
|---|---:|---:|---:|---:|
| FP32 | ok | 0.1443 | 229.28 | 331.12 |
| FP16 | ok | 0.1402 | 234.09 | 175.26 |
| BF16 | ok | 0.1622 | 208.28 | 175.26 |
| INT8 | ok | 0.3697 | 86.95 | 131.73 |
| INT4 | ok | 0.2301 | 141.27 | 116.38 |

---

## 5. Sample Output Comparison

All tested modes generated essentially the same continuation pattern for the selected prompt. The observed output was:

`Hello, I am testing low precision and quantized inference performance.`

followed by repeated newline characters.

This indicates that under this short-generation test, reduced precision and quantization did not visibly break the output behavior.

---

## 6. Analysis

### FP32 Baseline
FP32 served as the full-precision baseline. It delivered strong throughput, but used the largest amount of GPU memory at approximately 331 MB.

### FP16
FP16 achieved the best overall trade-off in this experiment. It slightly outperformed FP32 in throughput while reducing peak memory usage from 331 MB to about 175 MB. This makes FP16 the most practical option among the tested configurations for this workload on RTX 3060.

### BF16
BF16 provided memory usage similar to FP16, but its throughput was lower and latency was higher. This suggests that BF16 did not provide a performance advantage on this hardware setup.

### INT8
INT8 quantization significantly reduced memory usage to around 132 MB. However, it was much slower than FP32 and FP16 in this benchmark. This is a common outcome for smaller models, where quantization overhead and backend kernel efficiency can dominate the performance result.

### INT4
INT4 achieved the smallest memory footprint at approximately 116 MB. Its throughput was better than INT8, although still lower than FP32 and FP16. This indicates that INT4 offered the strongest memory savings while maintaining better efficiency than INT8 in this specific setup.

---

## 7. Key Findings

- FP16 produced the best balance of speed and memory efficiency.
- BF16 reduced memory usage but did not improve performance over FP16.
- INT8 and INT4 both reduced GPU memory consumption significantly.
- INT8 was the slowest mode in this benchmark.
- INT4 used the least memory and performed better than INT8, but still did not surpass FP16.
- For a small model like `distilgpt2`, quantization does not necessarily improve inference speed.

---

## 8. Limitations

This experiment has several limitations:

- Only one relatively small model (`distilgpt2`) was tested.
- The batch size was fixed at 1.
- Only one prompt was used.
- Only greedy decoding was evaluated.
- Quantization performance may differ for larger models or different backends.

Because of these limitations, the results should be interpreted as a workload-specific case study rather than a universal conclusion.

---

## 9. Conclusion

This experiment compared low-precision and quantized inference modes on GPU using `distilgpt2`.

The results show that FP16 was the best practical setting for this workload, offering slightly better throughput than FP32 while using much less memory. BF16 did not provide an advantage on this hardware. INT8 and INT4 both reduced memory usage further, with INT4 achieving the lowest memory footprint. However, for this small model, quantization did not improve speed and instead introduced additional overhead.

Overall, the experiment demonstrates that lower numerical precision and quantization can reduce memory usage effectively, but the best choice depends on the specific hardware, model size, and backend implementation.

---

## 10. Artifact Summary

Generated files:

- `quantization/benchmark_quantization.py`
- `quantization/run_quantization.sh`
- `quantization/results/fp32.json`
- `quantization/results/fp16.json`
- `quantization/results/bf16.json`
- `quantization/results/int8.json`
- `quantization/results/int4.json`
- `quantization/results/summary.json`

These artifacts provide reproducible benchmark outputs for all tested precision modes.



Framework	Precision	Avg Latency (ms)	Max Abs Diff	Mean Abs Diff	Allclose
PyTorch	fp32	5.356	-	-	-
PyTorch	fp16	4.613	-	-	-
ONNX Runtime	fp32	2.849	0.0133	0.0030	true
ONNX Runtime	fp16	2.051	0.125	0.0211	false



## ONNX Runtime CUDA graph optimization benchmark

Model: DistilGPT2  
Input: batch_size=1, seq_len=32  
Provider: CUDAExecutionProvider  
Warmup runs: 5  
Test runs: 20  

### FP32

| Graph optimization | Avg latency ms | Min ms | Max ms | Throughput samples/s | Correctness |
|---|---:|---:|---:|---:|---|
| disable | 4.5899 | 3.4266 | 8.0938 | 217.87 | allclose |
| basic | 3.3221 | 2.9958 | 4.6627 | 301.01 | allclose |
| extended | 3.0591 | 2.8663 | 4.6089 | 326.89 | allclose |
| all | 3.6661 | 3.1032 | 5.1461 | 272.77 | allclose |

### FP16

| Graph optimization | Avg latency ms | Min ms | Max ms | Throughput samples/s | Correctness |
|---|---:|---:|---:|---:|---|
| disable | 3.7569 | 2.3208 | 5.1517 | 266.18 | allclose |
| basic | 2.9696 | 2.1983 | 5.9450 | 336.75 | allclose |
| extended | 2.6620 | 1.9083 | 6.1890 | 375.66 | allclose |
| all | 3.1502 | 1.9609 | 4.7355 | 317.44 | allclose |

Best configuration: FP16 + CUDAExecutionProvider + graph optimization `extended`, with 2.662 ms average latency.
当前环境下，FP32 最优是：

text

它的平均延迟最低：

text
3.059 ms
相比 disable：

text
speedup = 4.5899 / 3.0591 = 1.50x
也就是大约 1.5x 加速。

比较有意思的是：

text
all 比 extended 慢
这在 ONNX Runtime 里并不罕见。ORT_ENABLE_ALL 会启用更多 aggressive graph rewrite/fusion，但不一定总是对当前模型、当前输入形状、当前 GPU kernel dispatch 最优。



你的实测：

text
FP32 extended: 3.059 ms
FP32 all:      3.666 ms

FP16 extended: 2.662 ms
FP16 all:      3.150 ms
说明 all 并不是最优。可能原因包括：

all 启用的某些 transformer graph rewrite 在当前模型上收益不大。
某些 fusion 改变了 kernel 组合，反而带来额外开销。
对于 batch=1、seq_len=32，小 shape 下 aggressive fusion 不一定占优。
可能存在额外 Cast/Memcpy/layout transform。
distilgpt2 较小，kernel launch 和调度开销占比高。


## ONNX Runtime CUDA IO Binding Benchmark

Model: DistilGPT2  
Input shape: batch_size=1, seq_len=32  
Provider: CUDAExecutionProvider  
Graph optimization level: extended  
Warmup runs: 20  
Test runs: 100  

| Precision | IO Binding | Output Copy Included | Avg latency ms | Min ms | Max ms | Throughput samples/s |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | false | false | 3.3567 | 2.6629 | 5.4069 | 297.91 |
| FP32 | true | false | 2.3875 | 2.0716 | 4.4439 | 418.85 |
| FP32 | true | true | 3.3103 | 2.6970 | 5.8655 | 302.08 |
| FP16 | false | false | 2.3801 | 1.8017 | 3.9170 | 420.16 |
| FP16 | true | false | 1.8517 | 1.4209 | 2.2584 | 540.04 |
| FP16 | true | true | 2.1498 | 1.8891 | 3.5768 | 465.15 |

The best measured configuration was FP16 with CUDAExecutionProvider, graph optimization level `extended`, and IO Binding enabled. It achieved 1.8517 ms average latency without output copy and 540.04 samples/s throughput.

Compared with FP32 CUDA inference without IO Binding, FP16 + IO Binding reduced average latency from 3.3567 ms to 1.8517 ms, corresponding to a 1.81x speedup.

When including output copy latency, FP16 + IO Binding achieved 2.1498 ms average latency, corresponding to a 1.56x speedup over FP32 CUDA inference without IO Binding.

Output copy had a measurable impact because the logits tensor has shape [1, 32, 50257]. For FP16 this output tensor is approximately 3.07 MB and added about 0.30 ms. For FP32 it is approximately 6.14 MB and added about 0.92 ms.

ONNX Runtime emitted a warning that 6 Memcpy nodes were inserted for CUDAExecutionProvider. This may negatively affect performance and may prevent CUDA Graph capture. Further profiling is needed to identify the corresponding CPU/GPU copy nodes.
MD


## FP16 IO Binding Sequence Length Scaling with Output Copy

Model: DistilGPT2  
Provider: CUDAExecutionProvider  
Precision: FP16  
Graph optimization level: extended  
Batch size: 1  
IO Binding: enabled  
Output copy included: true  
Warmup runs: 50  
Test runs: 500  

| Seq len | Avg latency ms | Min ms | Max ms | Samples/s | Approx tokens/s |
|---:|---:|---:|---:|---:|---:|
| 16 | 2.8320 | 1.6897 | 8.9705 | 353.11 | 5650 |
| 32 | 2.5463 | 1.9468 | 5.5570 | 392.73 | 12559 |
| 64 | 2.8211 | 2.1872 | 6.2511 | 354.47 | 22686 |
| 128 | 4.1095 | 3.2498 | 12.4301 | 243.34 | 31148 |

Including output copy made latency scale more noticeably with sequence length, especially at seq_len=128. This is expected because the logits tensor shape is [1, seq_len, 50257], so the output transfer size grows linearly with sequence length.

For FP16, the logits output size is approximately:
- seq_len=16: 1.53 MB
- seq_len=32: 3.07 MB
- seq_len=64: 6.14 MB
- seq_len=128: 12.27 MB

These results suggest that for this workload, GPU forward compute is relatively fast, while copying full logits back to CPU becomes a significant component of end-to-end latency at larger sequence lengths.

In practical autoregressive decoding, copying full [batch, seq_len, vocab] logits is often unnecessary. A better design would return only the last-token logits or perform argmax/top-k sampling on GPU before transferring a much smaller result to CPU.
MD


在 DistilGPT2 FP16 + ONNX Runtime CUDA 推理实验中，将模型输出从完整序列 logits [B, S, V] 改为仅输出最后一个 token 的 logits [B, V] 后，结果与 PyTorch FP16 参考保持一致，allclose=true。性能方面，短序列下收益较小，但随着序列长度增长，last-token logits 优化可以显著降低端到端延迟。在更接近真实服务场景的 server_realistic 模式下，seq_len=128/256/512 时平均延迟分别降低约 28.9% / 36.2% / 45.2%，其中 seq_len=512 时吞吐从 108.19 samples/s 提升到 197.26 samples/s，约为 1.82x。这表明，对于自回归生成场景，如果只需要最后一个 token 的预测结果，导出仅返回 last-token logits 的模型可以有效减少无用计算和输出传输开销，尤其适合长上下文推理。

可以让生成循环尽量在 GPU 上完成，最后只把 token ids 传回 CPU，再在 CPU 上 decode 成文本
对于高性能 LLM 推理，推荐优先级是：

最好
GPU:
Transformer forward
last-token logits
sampling / argmax / top-k / top-p
生成 token id
更新生成状态
CPU:
只接收 token id
tokenizer.decode
返回文本

ONNX Runtime TensorRT EP vs CUDA EP 
性能基准测试：distilgpt2 (Batch=4, SeqLen=64)
针对 distilgpt2_forward_fp16_last_logits.onnx 模型，在 Batch Size 为 4、序列长度为 64 的配置下，ONNX Runtime TensorRT EP 展现出显著的性能优势。
延迟优化： TensorRT EP 的平均延迟为 3.27 ms，相比 CUDA EP 的 5.25 ms 实现了 1.61倍 的加速（延迟降低 37.8%）。
稳定性极佳： TensorRT EP 的标准差仅为 0.16 ms，表明推理过程极其稳定，未出现小 Batch 场景下常见的尾延迟抖动。
执行分析： ORT 性能分析显示，100.00% 的执行时间由 TensorrtExecutionProvider 承担。整个计算图被成功融合为单个 TensorRT 内核（TRTKernel...），且无任何算子回退（Fallback）至 CUDA 或 CPU。
优化状态： 系统成功生成并加载了针对 sm_86 架构（NVIDIA Ampere）的 FP16 引擎缓存，确保了硬件利用率的最大化。

本项目中，FP16 TensorRT 是最实用的 GPU 部署优化方案；INT8 dynamic quantization 对 CPU 部署和模型压缩有明显价值，但存在更高精度风险，且性能仍无法超过 GPU FP16 TensorRT。



INT8 QDQ TensorRT baseline succeeded.

Model:
./quantization/results/distilgpt2_forward_int8_qdq_trt_patch_bias.onnx

Input:
input_ids: [4,64] int64
attention_mask: [4,64] int64

ORT:
graph_optimization_level = ORT_DISABLE_ALL

TensorRT EP:
trt_int8_enable = True
trt_fp16_enable = True
trt_engine_cache_enable = True
trt_timing_cache_enable = True
trt_builder_optimization_level = 0
trt_max_workspace_size = 512MB
profile min/opt/max = 4x64

Resolved issues:
1. ORT graph optimization created TensorRT-incompatible Gemm_bias_dq pattern.
   Fixed by ORT_DISABLE_ALL.

2. TensorRT engine build caused WSL OOM kill.
   Fixed by lowering builder optimization level to 0 and workspace to 512MB,
   plus recommending more swap/WSL memory.

3. TensorRT EP bool options using 1/0 caused provider creation error and CPU fallback.
   Fixed by using True/False strings.

4. ONNX model has fixed input shape [4,64].
   TensorRT profile must match 4x64.

Verification:
Verbose ORT log shows:
All nodes placed on [TensorrtExecutionProvider]. Number of nodes: 1

Conclusion:
TensorRT INT8 QDQ session is active and covers the full graph.

| 测试场景 | 端到端总延迟 (ms) | 单 Token 解码延迟 (ms) | 总吞吐量 (tokens/s) |
| :--- | :--- | :--- | :--- |
| 纯 CPU (FP32) | 805.21 | 10.15 | 394.19 |
| 纯 GPU (FP32) | 448.68 | 6.82 | 586.86 |
| 混合加速 (CUDA预填充 + TensorRT解码) | 285.03 | 4.26 | 938.66 |
如果你的应用场景对实时性要求极高（比如在线客服、实时语音转文字对话），强烈建议直接采用第三行的 CUDA + TensorRT 混合部署方案。虽然启动时多等了几秒钟，但运行起来那种“秒回”的流畅感绝对是物超所值的！

在 DistilGPT2 KV-cache 自回归生成场景下，采用 CUDA 执行 prefill，并将 token-by-token decode 阶段切换到 TensorRT FP16 后，decode 延迟从 6.82 ms/token 降低到 4.26 ms/token，batch decode 吞吐从 586.9 tok/s 提升到 938.7 tok/s，端到端吞吐从 570.6 tok/s 提升到 898.2 tok/s。相较 CUDA baseline，decode 阶段约获得 1.60x 加速，端到端约获得 1.57x 加速。


c11_llm_kv_prefill_decode_benchmark：
1. FP32 CPU 路径成功，可作为 correctness baseline。
2. FP32 CUDA 路径成功，相比 CPU 有明显加速。
3. FP16 CUDA ONNX 路径失败，原因是 FP16 ONNX 转换后模型图不合法。
4. TensorRT FP16 decode-only 路径成功，是当前最佳性能路径。
5. INT8 QDQ 路径失败，主要问题为 calibration input dtype 不匹配，后续还可能涉及 TensorRT QDQ 兼容性问题。


要做 fair benchmark，必须让：
text
FP32_KV_CPU
FP32_KV_CUDA
FP32_PREFILL_CUDA_DECODE_TRT_FP16_DECODE_ONLY
都基于一个稳定的 decode ONNX 图。
一句话总结
本次实验成功验证了 prefill 走 ORT CUDA FP32、decode 走 TensorRT FP16 的 KV-cache decode-only 优化路径；它将 decode/token 从 CUDA FP32 的 9.225 ms 降到 4.723 ms，decode 吞吐提升约 1.95x，端到端提升约 1.91x。但 TRT FP16 路径与 FP32 baseline 存在生成差异，因此更适合性能优先场景；若要求严格一致性，应优先使用 FP32 CUDA 路径或进一步约束 TRT 精度与 fusion。



第一步：TRT FP32 decode 实验（基准线确立）
这一步的核心是排除法。TensorRT 在构建引擎时，会自动进行算子融合（比如将 Conv + Bias + ReLU 合并为一个内核）。如果 TRT FP32 模式下依然出现大量 mismatch，说明误差并非来自低精度计算，而是 TRT 的图优化（Graph Optimization）或算子融合改变了计算顺序，或者某些算子回退到了 CPU 执行（Fallback），导致了与原始框架的数值不一致。


FP32(CPU)，相比FP32 prefill + decode, FP32 prefill + TensorRT FP32 decode-only 在保持生成结果完全一致的情况下，
decode/token 从 CUDA FP32 的 9.43 ms 降低到 5.18 ms，
约 1.82x 加速。

TensorRT FP16 decode-only 进一步降低到 4.63 ms/token，
但 logits cosine 从 0.9999997 下降到 0.9233，
top1 不一致，生成出现 2 个 token mismatch。
因此当前误差主要来自 FP16 精度，而不是 TensorRT 本身。

第一步（当前阶段）：先用手工规则保底。
直接用你手里的 convert_float_to_float16 加上默认的敏感算子黑名单，快速生成一个 mixed ONNX 模型。把它丢进你的 ORT + TRT EP 框架里跑一下 Benchmark。
如果精度达标（比如 top1_match_rate 回到 0.99+），那皆大欢喜，直接上线！
如果精度还有瑕疵，你可以观察 mismatch 的情况，适当往 op_block_list 里加几个算子（比如 Add 或 Where），再次转换测试。
第二步（进阶阶段）：如果手工调优遇到瓶颈，再考虑“自动驾驶”。
如果你发现怎么调整黑名单，精度和速度都无法兼顾，或者你想追求极致的性能压榨，那时候再花精力去准备 decode 的校准数据，尝试跑一遍 auto_convert_mixed_precision，看看它能不能帮你找出一些意想不到的敏感节点。


按 decode/token ms 从快到慢：

Case	decode/token	decode tok/s batch	e2e	e2e tok/s batch
FP32_PREFILL_CUDA_DECODE_TRT_FP16_DECODE_ONLY	4.175 ms	958.05	280.746 ms	911.86
FP32_PREFILL_CUDA_DECODE_TRT_MIXED_FP16_KEEP_SENSITIVE_FP32_DECODE_ONLY	4.609 ms	867.81	313.084 ms	817.67
FP32_PREFILL_CUDA_DECODE_TRT_FP32_DECODE_ONLY	4.779 ms	836.99	320.205 ms	799.49
FP32_KV_CUDA	8.618 ms	464.13	565.857 ms	452.41
FP32_KV_CPU	14.093 ms	283.82	1181.964 ms	216.59
TensorRT decode-only 执行显著提升了自回归解码性能。
相比 FP32 CUDA KV baseline，TensorRT FP32 decode 将 decode 延迟从 8.618 ms/token 降低到 4.779 ms/token，获得约 1.80 倍加速。
进一步使用 full FP16 TensorRT decode 后，decode 延迟降低到 4.175 ms/token，相比 FP32 CUDA KV baseline 获得约 2.06 倍加速，相比 TensorRT FP32 decode 获得约 1.15 倍加速。
Mixed-FP16 keep sensitive FP32 模型达到 4.609 ms/token，相比 FP32 CUDA KV baseline 加速约 1.87 倍，相比 TensorRT FP32 decode 加速约 1.04 倍。它比 full FP16 慢约 10.4%，但数值精度明显更接近 FP32。


## Correctness

We evaluated three TensorRT decode-only configurations against the FP32 CUDA KV-cache baseline using a locked correctness smoke test with 3 real prompts covering QA, code, and reasoning.

All TensorRT configurations passed the correctness test. Each candidate achieved 100% top-1 match rate, 100% top-5 containment rate, and no observed token mismatch. The FP32 TensorRT decode-only path achieved the highest numerical similarity with cosine mean 0.9999999075, while both FP16 and mixed FP16/FP32 decode-only paths maintained cosine similarity above 0.99999.

| Candidate | Top-1 Match | Top-5 Contains | Cosine Mean | Cosine Min | Mismatch Rate |
|---|---:|---:|---:|---:|---:|
| TRT FP32 decode-only | 1.0000 | 1.0000 | 0.9999999075 | 0.9999995828 | 0.0000 |
| TRT FP16 decode-only | 1.0000 | 1.0000 | 0.9999919633 | 0.9999905825 | 0.0000 |
| TRT mixed FP16/FP32 decode-only | 1.0000 | 1.0000 | 0.9999919341 | 0.9999897480 | 0.0000 |

## Performance

TensorRT decode-only optimization significantly improved decode latency and end-to-end latency compared with the FP32 CUDA baseline.

| Case | Prefill ms | Decode ms/token | E2E ms | E2E Speedup vs CUDA |
|---|---:|---:|---:|---:|
| TRT FP16 decode-only | 13.407 | 4.193 | 281.756 | 2.24x |
| TRT mixed FP16/FP32 decode-only | 18.659 | 4.555 | 310.174 | 2.03x |
| TRT FP32 decode-only | 13.956 | 4.885 | 326.567 | 1.93x |
| FP32 CUDA baseline | 15.729 | 9.596 | 629.875 | 1.00x |
| FP32 CPU baseline | 189.867 | 13.186 | 1033.776 | 0.61x |

The fastest configuration was TRT FP16 decode-only, achieving 281.756 ms E2E latency and 4.193 ms/token decode latency, corresponding to a 2.24x E2E speedup and 2.29x decode speedup over the FP32 CUDA baseline, while preserving identical top-1 generation results in the correctness smoke test.

这轮实验可以总结为：

TensorRT decode-only 优化显著降低了 DistilGPT2 KV-cache 推理中的 decode latency。
相比 FP32_KV_CUDA baseline，TRT FP16 decode-only 获得最高性能，E2E latency 从 629.875 ms 降至 281.756 ms，达到约 2.24x E2E 加速；
decode/token 从 9.596 ms 降至 4.193 ms，达到约 2.29x decode 加速。
同时，correctness smoke test 显示所有 TensorRT decode-only candidate 在 3 个真实 prompt 上均达到 100% top-1 match rate、100% top-5 contains rate，并且没有观察到 token mismatch。

TRT FP32 decode-only 的 cosine similarity 最高，接近完全数值一致，cosine mean 为 0.9999999075。
TRT FP16 decode-only 与 mixed FP16/FP32 版本虽然 cosine similarity 稍低，但仍保持在 0.99999 以上，且 top-1 生成结果完全一致。
因此，在当前 smoke correctness 覆盖范围内，FP16 TensorRT decode-only 是性能最优且 correctness 通过的配置。

c22_llm_kv_memcpy_fallback_benchmark：
decode 第 0 步输入给 ONNX Runtime 的 numpy 数据总量是 9 MB，其中几乎全部是 6 层 transformer 的 past key/value cache。由于这些 past KV 是 CPU numpy，而 decode 在 GPU/TRT 上执行，所以每个 decode step 都需要把越来越大的 KV cache 从 CPU 拷到 GPU。结合 decode outputs 里 present KV 又返回 CPU，可以确认当前存在严重的 KV cache CPU/GPU 往返问题，下一步应该优先做 ORT IOBinding，让 KV cache 常驻 GPU。
本实验确认，在 ONNX Runtime 没有 graph-level CPU fallback 的情况下，LLM decode 仍可能因为 Python API 边界上的 KV cache numpy 往返产生显著隐性拷贝。
该问题本质上需要 GPU-resident KV cache 管理与调度机制解决，这也是 vLLM 等推理引擎的核心设计方向。


📝 C7: 低精度与量化实验报告
1. 实验目标
本实验旨在评估低精度推理和权重量化对模型性能的影响。具体而言，实验使用相同的模型和提示词，对比了 FP32、FP16、BF16、INT8 和 INT4 五种模式下的推理表现。
评估重点集中在以下指标：
推理延迟
吞吐量（每秒生成的 Token 数）
GPU 显存峰值占用
输出稳定性
2. 实验设置
模型
模型名称：distilgpt2
本地路径：./hf_models/distilgpt2
硬件与软件环境
GPU：NVIDIA GeForce RTX 3060
CUDA 可用性：True
PyTorch 版本：2.10.0+cu128
bitsandbytes 版本：0.49.2
基准测试配置
提示词：Hello, I am testing low precision and quantized inference performance.
最大新生成 Token 数：32
预热运行次数：3
正式测试运行次数：10
解码策略：贪婪解码（do_sample=False）
3. 方法论
我们编写了一个基准测试脚本，用于测试五种精度模式：
FP32
FP16
BF16
INT8
INT4
对于 FP32、FP16 和 BF16，模型直接以指定的数值精度加载。对于 INT8 和 INT4，则通过 Hugging Face Transformers 库调用 bitsandbytes 后端来实现量化推理。
每种配置都使用相同的模型和相同的提示词进行测试。在收集数据之前，先执行了几次预热运行以减少初始化的影响。随后，基准测试记录了以下数据：
平均推理延迟
最小和最大延迟
平均吞吐量（tokens/sec）
GPU 显存峰值占用
一段生成的示例文本
4. 实验结果
表格
精度模式	状态	平均延迟 (秒)	吞吐量 (Tokens/秒)	显存峰值 (MB)
FP32	ok	0.1443	229.28	331.12
FP16	ok	0.1402	234.09	175.26
BF16	ok	0.1622	208.28	175.26
INT8	ok	0.3697	86.95	131.73
INT4	ok	0.2301	141.27	116.38
5. 示例输出对比
所有测试模式针对选定的提示词，都生成了本质上相同的续写模式。观察到的输出为：
Hello, I am testing low precision and quantized inference performance.
后面跟着一连串的换行符。
这表明，在这项短时生成的测试中，降低精度和量化并没有明显破坏输出行为。
6. 结果分析
FP32 基准
FP32 作为全精度基准，提供了强劲的吞吐量，但占用了最大的显存，约为 331 MB。
FP16
FP16 在本次实验中取得了最佳的综合表现。它的吞吐量略高于 FP32，同时将显存峰值占用从 331 MB 降低到了约 175 MB。这使得 FP16 成为 RTX 3060 上处理此项工作负载最实用的选择。
BF16
BF16 的显存占用与 FP16 相似，但其吞吐量较低，延迟较高。这表明在此硬件配置下，BF16 并未带来性能优势。
INT8
INT8 量化将显存占用显著降低到了 132 MB 左右。然而，在此基准测试中，它的速度远低于 FP32 和 FP16。对于较小的模型，这是一种常见的结果，因为量化带来的开销和后端内核的效率问题可能会主导最终的性能表现。
INT4
INT4 实现了最小的显存占用，约为 116 MB。其吞吐量优于 INT8，尽管仍低于 FP32 和 FP16。这表明在此特定设置下，INT4 在提供最强显存节省的同时，保持了比 INT8 更高的效率。
7. 主要发现
FP16 在速度和显存效率之间取得了最佳平衡。
BF16 降低了显存占用，但性能并未优于 FP16。
INT8 和 INT4 都显著减少了 GPU 显存消耗。
INT8 是本次基准测试中最慢的模式。
INT4 占用的显存最少，表现优于 INT8，但仍不及 FP16。
对于像 distilgpt2 这样的小模型，量化并不一定能提高推理速度。
8. 局限性
本实验存在以下几个局限性：
仅测试了一个相对较小的模型（distilgpt2）。
批处理大小（Batch Size）固定为 1。
仅使用了一个提示词。
仅评估了贪婪解码。
对于更大的模型或不同的后端，量化性能可能会有所不同。
鉴于这些局限性，应将结果解读为特定工作负载的案例研究，而非普适性结论。
9. 结论
本实验在 GPU 上使用 distilgpt2 对比了低精度和量化推理模式。
结果表明，FP16 是此项工作负载的最佳实用设置，它提供了比 FP32 略高的吞吐量，同时占用的显存少得多。BF16 在此硬件上并未展现出优势。INT8 和 INT4 进一步降低了显存占用，其中 INT4 实现了最低的显存占用。然而，对于这个小模型，量化并未提升速度，反而引入了额外的开销。
总体而言，实验表明降低数值精度和量化可以有效减少显存占用，但最佳选择取决于具体的硬件、模型大小和后端实现。 量化主要节省显存，不一定自动提升速度。
量化有两个主要收益方向：

压缩模型大小 / 降低显存
可能提升推理速度
但“可能提升速度”取决于：

硬件是否对该低比特有高效支持
backend 是否有高效 kernel
模型规模是否足够大
batch size 是否足够大
是否 memory-bound