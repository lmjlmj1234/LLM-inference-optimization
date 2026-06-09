# Attention 实验报告

## 1. 实验目标

本实验属于项目 C 的 C6 阶段，目标是围绕 Transformer 推理中的 attention 路径做进一步分析，重点回答以下问题：

1. PyTorch SDPA 相比手写 manual attention 是否更快？
2. prefill 和 decode 两个阶段的 attention 性能特征是否不同？
3. dynamic KV cache 增长和 preallocated KV cache 更新两种 decode 路径有何差异？
4. attention 是否已经成为当前推理链路中的下一阶段主要优化对象？
5. 从理论 tensor size 和 KV cache size 的角度，prefill 与 decode 的 memory 特征分别是什么？
6. 实现了一个最小化的 HIP attention toy kernel，用于演示 attention 相关计算的低层 GPU 编程方法。该 kernel 计算单个 query 与一段 key 序列之间的点积，对应 scaled dot-product attention 中 QK^T 分数计算的核心子步骤，并使用 CPU reference 做正确性校验
---

## 2. 实验环境

### 2.1 硬件环境
- GPU：`[填写]`
- 显存：`[填写]`
- CPU：`[填写，可选]`

### 2.2 软件环境
- OS：`[填写]`
- ROCm 版本：`[填写]`
- PyTorch 版本：`[填写]`
- Python 版本：`[填写]`

### 2.3 实验配置
- batch size：`[填写，例如 1, 2]`
- num_heads：`[填写，例如 8]`
- head_dim：`[填写，例如 64]`
- seq_len：`[填写，例如 128, 256, 512]`
- decode_steps：`[填写，例如 64]`
- dtype：`[填写，例如 fp16]`

---

## 3. 实验方法

### 3.1 对比对象
本实验比较两种 attention 实现：

- **manual attention**  
  即按标准 scaled dot-product attention 手写实现：
  - `QK^T`
  - scaling
  - causal mask
  - softmax
  - `softmax(scores) @ V`

- **PyTorch SDPA**  
  即：
  `torch.nn.functional.scaled_dot_product_attention`

### 3.2 测试阶段
本实验分别对以下两个阶段进行测试：

- **prefill**
  - 输入形状为 `[B, H, T, D]`
  - 一次性处理完整 prompt
- **decode**
  - 每一步 query 长度为 1
  - K/V 随历史长度增长
  - 模拟 token-by-token generation

### 3.3 decode 两种 cache 更新方式
本实验对 decode 又进一步拆成两种模式：

- **dynamic cat**
  - 每一步使用 `torch.cat` 追加新的 K/V
  - 更接近动态增长 cache 的路径
- **preallocated cache**
  - 一次性分配完整 K/V cache
  - 每一步原地写入新的 K/V
  - 更接近规整化后的 decode 路径

### 3.4 指标
本实验主要关注：

- prefill latency（ms）
- decode latency（ms）
- theoretical QKV tensor size
- theoretical score/prob tensor size
- theoretical KV cache size

说明：
本实验没有将 runtime peak memory 作为主要指标，因为其结果容易受到 allocator、backend 实现细节和缓存复用策略影响，因此本阶段更关注 latency 与理论 tensor size 分析。

---

## 4. 理论分析
## Prefill：manual attention vs SDPA
代表性结果
impl	bs	heads	hdim	seq	dtype	prefill_ms
manual	1	8	64	128	float16	0.186
sdpa	1	8	64	128	float16	0.065
manual	1	8	64	256	float16	0.179
sdpa	1	8	64	256	float16	0.047
manual	1	8	64	512	float16	0.199
sdpa	1	8	64	512	float16	0.078
对应 summary 中的 speedup：

seq=128：SDPA 相比 manual 2.86x
seq=256：SDPA 相比 manual 3.81x
seq=512：SDPA 相比 manual 2.55x
improvement 百分比：

seq=128：65.05%
seq=256：73.74%
seq=512：60.80%
结果解读
从 prefill 结果看，SDPA 在所有测试序列长度上都显著快于 manual attention，并且提升幅度较大，整体在 2.5x ~ 3.8x 之间。

这说明在 prefill 阶段，attention 计算较为规则，Q/K/V 都是完整序列张量，比较适合由 PyTorch SDPA 这样的优化实现来处理。

相较之下，manual attention 需要显式执行：

QK^T
scaling
masking
softmax
P @ V
因此更容易受到中间张量读写和通用实现开销影响。

从趋势上看，这组三个点并没有严格单调增长，说明在当前小规模 benchmark 下，绝对时间已经很短，会受到：

kernel launch 开销
backend 调度波动
小样本 benchmark 抖动
的影响。但即便如此，SDPA 全部领先且优势明显，这个结论很稳定。

小结
本实验表明，在 prefill 阶段，SDPA 明显优于手写 manual attention。

这说明即使在较小 batch、较短序列下，attention kernel 的实现方式依然会对 prefill latency 产生明显影响。

结合 attention 的理论分析可以推断，随着序列长度增长，prefill 中 attention 中间张量的管理和访存效率会变得越来越重要，而 SDPA 在这方面表现出更好的实现效率。
 ## Decode（no-preallocated cache）：manual attention vs SDPA
代表性结果
impl	bs	heads	hdim	seq	decode_steps	dtype	decode_dynamic_ms
manual	1	8	64	128	64	float16	8.044
sdpa	1	8	64	128	64	float16	4.537
manual	1	8	64	256	64	float16	6.465
sdpa	1	8	64	256	64	float16	4.221
manual	1	8	64	512	64	float16	7.332
sdpa	1	8	64	512	64	float16	4.305
对应 summary 中的 speedup：

seq=128：1.77x
seq=256：1.53x
seq=512：1.70x
improvement 百分比：

seq=128：43.60%
seq=256：34.71%
seq=512：41.28%
结果解读
在 dynamic cat 的 decode 模式下，SDPA 依然稳定快于 manual attention，但提升幅度相比 prefill 略小，整体约为 1.5x ~ 1.8x。

这说明即使在 decode 阶段，attention 的实现本身仍然很重要；但同时也说明 decode 的总开销不只由 attention kernel 决定。

因为 dynamic cat 模式除了 attention 本身，还包含：

torch.cat 的重复执行
K/V cache 动态增长
额外的 tensor 分配与拷贝
token-by-token 路径的执行碎片化
所以相比 prefill，decode 的性能更像是一个“attention + cache 管理 + 执行路径动态性”的复合问题。

另外，这组三个点也没有随着 seq_len 严格单调上升，这提示当前 benchmark 里：

总步数固定为 decode_steps=64
单次耗时仍然较短
benchmark 波动会影响绝对值
但相对关系非常清晰：dynamic decode 下，SDPA 仍然 consistently 更优。

小结
在 dynamic cat 模式下，SDPA 对 decode 仍然有明显收益，说明 decode 阶段并不是“只受 cache 管理影响”，attention 实现本身仍然是重要因素。

不过相较 prefill，SDPA 在 decode 上的收益略小，这也符合 decode 更容易受路径动态性和历史 KV 访问影响的预期。


Decode（preallocated cache）：manual attention vs SDPA
代表性结果
impl	bs	heads	hdim	seq	decode_steps	dtype	decode_prealloc_ms
manual	1	8	64	128	64	float16	7.634
sdpa	1	8	64	128	64	float16	5.175
manual	1	8	64	256	64	float16	7.369
sdpa	1	8	64	256	64	float16	5.079
manual	1	8	64	512	64	float16	7.231
sdpa	1	8	64	512	64	float16	4.623
对应 summary 中的 speedup：

seq=128：1.48x
seq=256：1.45x
seq=512：1.56x
improvement 百分比：

seq=128：32.21%
seq=256：31.08%
seq=512：36.07%
结果解读
在 preallocated cache 模式下，SDPA 同样稳定优于 manual attention，整体提升约为 1.45x ~ 1.56x。

这个结果说明，即使把 cache 更新路径规整化、避免每步 torch.cat，attention kernel 本身仍然有显著优化空间。

也就是说，preallocation 并没有“消除” attention 实现差异，只是去掉了部分动态 cache 管理开销。

值得注意的是，preallocated 模式下 SDPA 相对 manual 的收益，整体与 dynamic 模式接近，但略有不同：

dynamic: 约 1.53x ~ 1.77x
preallocated: 约 1.45x ~ 1.56x
这意味着：

SDPA 的收益在 decode 中确实存在；
但 decode 总体不是只看 attention kernel，cache 管理方式也会影响最终 speedup 表现。
小结
在 preallocated decode 路径中，SDPA 仍明显优于 manual attention。

这说明 attention 实现优化本身对 decode 是有实际价值的，而不仅仅是 prefill 才能受益。

但与 prefill 相比，decode 的 speedup 较小，表明 decode 更可能同时受 attention 读写、历史 KV 访问和小步执行开销共同影响。



## Dynamic cat vs Preallocated cache 对比
代表性结果
manual
seq=128：

dynamic = 8.044 ms
preallocated = 7.634 ms
speedup = 1.0537
improvement = 5.10%
seq=256：

dynamic = 6.465 ms
preallocated = 7.369 ms
speedup = 0.8773
improvement = -13.98%
seq=512：

dynamic = 7.332 ms
preallocated = 7.231 ms
speedup = 1.0140
improvement = 1.38%
sdpa
seq=128：

dynamic = 4.537 ms
preallocated = 5.175 ms
speedup = 0.8767
improvement = -14.06%
seq=256：

dynamic = 4.221 ms
preallocated = 5.079 ms
speedup = 0.8311
improvement = -20.33%
seq=512：

dynamic = 4.305 ms
preallocated = 4.623 ms
speedup = 0.9312
improvement = -7.39%
结果解读
这一部分结果很关键：preallocated cache 并没有稳定优于 dynamic cat。

更具体地说：

对 manual 而言：

seq=128 和 seq=512 时，preallocated 略快
seq=256 时反而更慢
整体收益非常小，且不稳定
对 SDPA 而言：

三个序列长度下 preallocated 都比 dynamic 更慢
慢幅约在 7% ~ 20% 之间
这说明在当前 benchmark 设置下，KV cache 预分配本身并不是 decode attention 性能的决定性因素。

换句话说，把 cache 先分好，并不自动意味着 attention 路径会更快。

可能的原因包括：

当前 benchmark 中 dynamic cat 的额外开销没有想象中大；
preallocated 路径虽然避免了 cat，但每步切片 view、写入和后续 attention 调用也有自己的开销；
在 decode 里，真正更重的部分可能仍然是：
attention 对历史 KV 的读取
小步执行带来的调度/launch 开销
backend 对不同路径的实现差异
这个结论与前面 C3 的经验是相符的：

预分配 cache 不一定天然带来大幅加速，尤其当主要瓶颈已经转移到 attention 与 decode 执行本身时。

小结
dynamic 与 preallocated 的对比表明，cache 更新方式对性能有影响，但不是当前 decode attention benchmark 的主导因素。

在这组实验中，preallocated 没有表现出稳定优势，说明仅仅优化 cache 组织方式，不足以解释 decode 的主要性能差异。

这进一步支持一个判断：attention kernel 效率和历史 KV 访问模式，可能比 cache 预分配本身更关键。

### 4.3 理论分析结论
整体来看，SDPA 在所有测试项中都稳定优于 manual attention，没有出现任何一个配置下 manual 反超的情况。

这说明在当前环境中，PyTorch 提供的 SDPA 已经明显优于手写 attention 实现，是一个非常值得优先采用的优化方向。

从收益大小看：

prefill 的收益最大
decode 的收益次之
且 dynamic / preallocated 两类 decode 下的收益都明显存在
这说明：

attention kernel 本身在 prefill 和 decode 中都重要；
但 prefill 因为计算更规则、更像完整大矩阵 attention，所以更容易从优化实现中受益；
decode 虽然也能从 SDPA 中获益，但其总性能更容易受到历史 KV 读取和执行碎片化影响，因此 speedup 不如 prefill 大。
总结
本实验的最明确结论之一是：

如果要在当前项目里优先替换 attention 实现，SDPA 是一个比 manual attention 明显更优的选择。

 
## 6. 综合分析

### 6.1 本实验最重要的发现
本实验有三个核心发现。

第一，SDPA 在 prefill 和 decode 两个阶段都稳定快于 manual attention。

其中 prefill 阶段 speedup 可达到 2.5x ~ 3.8x，decode 阶段也有 1.4x ~ 1.8x 左右的提升。这说明 attention kernel 的实现方式本身已经是一个重要性能因素。

第二，SDPA 在 prefill 上的收益明显大于 decode。

这与 attention 的理论特征一致：prefill 的计算更规则、更适合优化 kernel；而 decode 则更容易受历史 KV 访问、token-by-token 执行和路径碎片化影响，因此即使 attention 实现优化有效，其总 speedup 也会被其他因素稀释。

第三，preallocated cache 并没有在当前 benchmark 中表现出稳定优势。

与 dynamic cat 相比，preallocated 有时略快，有时更慢，整体没有形成一致结论。尤其在 SDPA 路径下，preallocated 甚至在三个序列长度上都略慢于 dynamic。

这说明当前 decode attention benchmark 的主要瓶颈很可能已经不在“是否提前分配 KV cache”，而更可能在：

attention 对历史 KV 的读取
decode 路径的小步执行开销
backend 对不同 attention 路径的实现效率

### 6.2 与前面 C2/C3/C4 结果的关系
本实验与前面 KV cache 和 compile 实验之间的关系如下：

- C2 说明了：prefill/decode 路径结构
- C3 说明了：cache 预分配本身收益有限或部分有效
- C4 说明了：compile 对动态路径更有帮助
- 当前 C6 attention 实验进一步说明： 要在当前项目里优先替换 attention 实现，SDPA 是一个比 manual attention 明显更优的选择

### 6.3 当前最可能的性能瓶颈
根据当前实验，更可能的瓶颈是：

- `[填写：attention kernel 效率]`
- `[填写：历史 KV 读取带来的 memory traffic]`
- `[填写：decode 小步执行的碎片化开销]`
- `[填写：cache 管理只是次要因素/重要但非决定性因素]`

### 6.4 本实验的局限性
本实验当前仍有以下局限：

1. 只是在 attention 级别进行 controlled benchmark，尚未覆盖完整真实模型
2. 尚未结合 rocprof / Omniperf 做 kernel 级 profiling
3. 尚未引入 paged KV cache / paged attention
4. 尚未覆盖真实 serving 并发场景

---

## 7. 最终结论

### 7.1 结论总结
本实验对比了 manual attention 与 PyTorch SDPA 在 prefill 和 decode 阶段的表现，并进一步比较了 dynamic cat 与 preallocated cache 两种 decode cache 路径。

结果表明：

SDPA 在所有测试配置中都稳定优于 manual attention；
prefill 阶段的 SDPA 收益最大，说明规则 attention 计算更能受益于优化实现；
decode 阶段 SDPA 同样有效，但收益小于 prefill，表明 decode 的瓶颈更复杂；
preallocated cache 没有表现出稳定优势，说明仅优化 cache 更新方式不足以主导 decode attention 性能；
因此，当前项目在 KV cache 和 compile 之后，attention kernel 效率与历史 KV 访问模式很可能是更值得优先关注的下一阶段优化方向。

 # ✅ 推荐：同时使用
model = MyTransformer()

# 1. 模型内部使用SDPA
class Attention(nn.Module):
    def forward(self, q, k, v):
        return F.scaled_dot_product_attention(q, k, v)
# 2. compile编译整个模型
model = torch.compile(model)


# 这样：
# - Attention内部：SDPA选择最优kernel
# - 整体流程：torch.compile进行跨算子优化

## 附录：原始结果文件

- `benchmarks/results/attention/prefill.csv`
- `benchmarks/results/attention/decode_dynamic.csv`
- `benchmarks/results/attention/decode_preallocated.csv`
- `benchmarks/results/attention/summary.csv`
- `benchmarks/results/attention/attention_results.md`
