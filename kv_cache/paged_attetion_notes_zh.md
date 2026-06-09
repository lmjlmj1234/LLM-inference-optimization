# Paged Attention 笔记（中文版）

## 1. 目标

本文档用于总结 paged KV cache 与 paged attention 的基本动机、核心思想和工程意义，重点回答以下问题：

1. 为什么单块连续 KV cache 在真实 LLM serving 系统中往往不够用？
2. paged KV cache 解决的核心问题是什么？
3. paged attention 是什么？
4. 为什么 paged attention 对 vLLM 这类现代推理系统非常重要？
5. 它与当前 Project C 中已有的 KV cache / decode 优化实验是什么关系？

---

## 2. 背景：自回归推理中的 KV Cache

在 decoder-only Transformer 的自回归推理中，每生成一个新 token，都需要依赖此前所有 token 的历史信息。

如果没有 KV cache：
- 历史 token 的 key/value 会被重复计算
- decode 延迟会随着序列变长而恶化
- 产生大量冗余计算

如果使用 KV cache：
- 历史 K/V 会被保留
- 新 token 只需要计算自己对应的新 K/V
- decode 避免了对历史部分的重复计算

因此，KV cache 是 Transformer decode 阶段最基本、最关键的优化之一。

但是，在真实 serving 系统中，“有 KV cache”并不等于“KV cache 管理得足够高效”。  
问题的关键不只是“存不存”，而是“怎么存、怎么扩展、怎么复用”。

---

## 3. 为什么单块连续 KV Cache 不够

最简单的 KV cache 实现通常假设：

- 每个请求拥有一块连续的 K cache
- 每个请求拥有一块连续的 V cache
- 随着生成长度增加，cache 按序增长

这种方式对单请求、小规模 benchmark 很直观，但在真实多请求 serving 系统中会遇到明显问题。

### 3.1 请求长度不固定
不同请求的：
- prompt 长度不同
- 输出长度不同
- 生命周期不同

这意味着系统很难事先为每个请求“刚好”分配一块合适大小的连续显存区域。

### 3.2 请求是动态到达和结束的
真实 serving 场景下：
- 新请求不断进入
- 旧请求不断完成
- 活跃请求集合持续变化

如果每个请求都需要一大块连续 KV 区域，那么系统需要频繁处理：
- 分配
- 扩容
- 释放
- 回收
- 可能的重新整理

这会让内存管理变得复杂。

### 3.3 容易产生碎片
不同长度请求不断申请和释放连续空间后，显存中会出现很多“空洞”。

结果是：
- 总显存可能还够
- 但连续可用大块空间不够
- 可用容量下降
- 内存利用率变差

这就是典型的碎片化问题。

### 3.4 不利于 continuous batching
现代 LLM serving 系统通常采用：
- dynamic batching
- continuous batching

它们要求系统能够灵活地：
- 接纳新请求
- 移除已结束请求
- 持续重组活跃 batch
- 尽量保持 GPU 忙碌

如果 KV cache 必须按“每个请求一整块连续区域”管理，就会让这类调度机制变得不灵活。

---

## 4. Paged KV Cache 的核心思想

Paged KV cache 的思想和操作系统中的分页机制非常相似。

它不要求每个请求的 KV cache 存在一块完整连续的大区域中，而是把显存中的 KV 空间拆成很多固定大小的小块（block / page）。

### 4.1 基本思路
- 物理显存中的 KV 空间被划分为若干固定大小的 block
- 每个请求维护自己的一张 block table
- 从逻辑上看，一个请求的 token 序列仍然是连续的
- 但从物理存储上看，这些 token 所在的 block 不需要连续

也就是说：

- 逻辑连续 ≠ 物理连续
- 一个请求的 KV cache 可以由多个分散 block 拼接而成
- 序列变长时，只需追加新 block
- 请求结束时，相关 block 可回收到 block pool 中复用

### 4.2 好处
Paged KV cache 的主要优势包括：

- 更灵活的显存管理
- 更容易处理动态增长
- 更容易支持多请求并发
- 更容易复用空闲 block
- 降低碎片问题
- 提高整体 KV cache 利用率

### 4.3 代价
Paged KV cache 的代价在于：

- 请求的 KV 不再是一整块连续 tensor
- attention 不能再简单假设 K/V 都能用一段连续地址直接访问
- 需要额外的 block 映射和寻址逻辑

这就引出了 paged attention。

---

## 5. 什么是 Paged Attention

Paged attention 可以理解为：

> **一种能够在 paged KV cache 布局下高效执行 attention 的机制或 kernel 设计。**

### 5.1 连续布局下的 attention
在最简单的连续 KV cache 布局中，一次 decode attention 可以很自然地看成：

- 当前 query：一个新 token
- 历史 keys：一整段连续 K
- 历史 values：一整段连续 V

这种布局下，索引逻辑非常简单。

### 5.2 分页布局下的 attention
在 paged KV cache 中：

- 历史 token 的 K/V 分散在多个 block 中
- 请求需要维护 block table
- 逻辑 token 位置需要映射到具体的物理 block

因此 attention 需要做的是：

1. 根据逻辑 token 位置找到对应 block
2. 从多个 block 中按正确顺序取出 K/V
3. 在逻辑连续的意义上完成 attention 计算

### 5.3 本质
所以 paged attention 的本质不是改写 attention 数学公式，而是：

- 在**逻辑连续、物理分块**的 K/V 存储上
- 仍然高效完成 attention 的访存和计算

因此它既是 attention 问题，也是 memory layout / serving systems 问题。

---

## 6. 为什么 Paged Attention 对现代 LLM Serving 很重要

paged attention 的重要性，不只在于“一个算子更快”，更在于它能支撑现代 LLM serving 系统的整体设计。

### 6.1 支持大量并发请求
真实在线服务中往往有很多用户同时请求推理，并且每个请求的长度都不同。  
paged KV cache 允许系统用 block 粒度管理显存，从而比“每请求一整块连续 buffer”更灵活。

### 6.2 提高显存利用率
相比简单的连续分配方案，paged 分配通常能减少：

- 为了扩容而过度预留的空间
- 因长度不规则导致的浪费
- 空闲小块无法利用的问题

从而提高单位显存可承载的请求数。

### 6.3 更适合 continuous batching
continuous batching 的核心是：
- 新请求可以动态加入
- 旧请求可以动态退出
- 系统持续重排活跃序列

paged KV cache 让这些操作在 block 粒度上进行，更适合 serving 系统长期运行。

### 6.4 影响的不只是单请求 latency
paged attention 的收益不仅体现在：
- 单个请求算得快不快

更体现在：
- 并发量能不能做大
- 吞吐能不能做高
- 显存能不能装下更多活跃上下文
- 系统整体是否具有良好的可扩展性

---

## 7. 它和前面 dynamic vs preallocated 实验的关系

在前面的 Project C 实验里，我们比较了：

- dynamic cache growth
- preallocated cache

这个比较依然有价值，但它研究的问题更偏向单请求、单路径层面。

### 7.1 dynamic vs preallocated 关注什么
它主要关注：

- cache 扩展时的运行时开销
- `torch.cat` vs 原地写入的差别
- decode 路径规整化后是否更快

这是一个**微观路径优化问题**。

### 7.2 paged KV cache 关注什么
paged KV cache 关注的是：

- 多请求条件下的显存组织方式
- block 级别的复用与回收
- 碎片控制
- serving 场景下的可扩展性

这是一个**系统级内存组织问题**。

### 7.3 关系总结
所以可以这样理解：

- **dynamic vs preallocated**：单请求 decode 路径如何管理 cache
- **paged KV cache**：多请求 serving 系统如何组织 cache 空间

它们相关，但不等价。

---

## 8. 为什么它对单请求 toy benchmark 没那么明显

对于单个请求、独占运行的 toy benchmark：

- 连续 KV cache 往往已经足够好
- 碎片问题基本不会暴露
- block 级管理的收益不明显
- 甚至额外映射逻辑还可能带来额外开销

但对于多请求 serving：

- 请求长度都不同
- 请求结束时间不同
- 新请求持续进来
- 需要长期复用显存
- 需要尽可能提高并发和吞吐

这时 paged attention 的系统价值就会显著提升。

因此，**paged attention 更像 serving-scale 优化，而不是单请求 microbenchmark 优化。**

---

## 9. 与 vLLM 的关系

paged attention 常与 vLLM 这类系统一起被提到。

### 9.1 为什么 vLLM 采用 paged KV cache
像 vLLM 这样的系统需要：

- 高 KV cache 利用率
- 对动态请求的灵活支持
- 对 continuous batching 的友好支持
- 在固定显存下尽可能容纳更多活跃请求

paged KV cache 正好适合这些需求。

### 9.2 为什么这重要
这种设计会直接影响：

- 单卡最大并发能力
- 实际吞吐
- 显存利用率
- 服务稳定性和可扩展性

### 9.3 对 Project C 的意义
即使 Project C 不从零实现完整 paged attention kernel，理解它也非常重要，因为它解释了：

- 为什么现代 serving 系统能显著优于简单 baseline
- 为什么“单请求优化”和“服务系统优化”不是一回事
- 为什么后续可以把研究方向延伸到 vLLM / serving backend 层面

---

## 10. Paged Attention 与 FlashAttention 的区别

这两个概念都和 attention 优化有关，但它们解决的问题不同。

### 10.1 FlashAttention
FlashAttention 主要关注：

- 减少 attention 中间张量 materialization
- 降低显存读写
- 提高 on-chip data reuse
- 提高 attention kernel 的 IO efficiency

### 10.2 Paged Attention
Paged attention 主要关注：

- 在 paged KV cache 布局下高效取数和计算
- 支持 serving 场景中的动态显存组织
- 支持 continuous batching 和多请求调度

### 10.3 简单区分
可以用一句话概括：

- **FlashAttention**：更偏 attention kernel 的 IO 优化
- **Paged Attention**：更偏 serving 场景的 KV cache 组织与访问优化

两者都重要，但关注层次不同。

---

## 11. Paged Attention 的挑战

Paged attention 很有价值，但实现起来并不简单。

### 11.1 寻址更复杂
因为 K/V 分散在多个 block 中，访问时需要查 block table，而不是顺着一段连续地址直接扫过去。

### 11.2 Kernel 实现更复杂
kernel 需要同时处理：

- block 到 token 的映射
- 多 block 顺序拼接
- 正确的 attention 顺序
- GPU 上的高效并行访问

### 11.3 后端支持差异
最终性能还会受到以下因素影响：

- backend 实现质量
- GPU memory subsystem 行为
- ROCm / Triton / PyTorch / serving framework 的支持程度

因此 paged attention 不是“概念上对了就一定快”，它很依赖工程实现质量。

---

## 12. 与当前 Project C 结论的衔接

当前 Project C 的实验已经表明：

- 仅仅预分配 KV cache，不一定带来显著端到端提升
- compile 对动态 decode 路径通常更有帮助
- decode 仍然是主要瓶颈
- attention 与历史 KV 访问模式可能是下一阶段重点

paged KV cache 与 paged attention 正是把这些结论从：

- 单请求 decode 优化

推进到：

- 多请求 serving 优化

它是当前 KV cache / attention / compile 研究之后，一个很自然的理论延伸方向。

---

## 13. Project C 可以继续做什么

如果后面继续推进，可以考虑：

1. 写一个小型 toy block table 示例
2. 做一个 paged KV cache vs contiguous KV cache 的机制对比图
3. 用 Python 实现一个教学版 paged attention 验证逻辑正确性
4. 调研 ROCm 环境下 vLLM / paged attention 的支持现状
5. 如果环境允许，尝试做 serving backend 层面的对比实验

---

## 14. 总结

KV cache 是自回归 decode 的基础优化，但在真实 serving 系统中，简单的连续 KV cache 管理方式并不理想。

Paged KV cache 通过：

- 把 KV 空间拆成固定大小 block
- 让逻辑连续不再依赖物理连续
- 提高 block 级别的复用能力

解决了多请求推理中的显存利用和动态管理问题。

Paged attention 则是在这种 block 化 KV 布局上，高效执行 attention 的机制。  
它的重要性不仅在于 attention kernel 本身，更在于：

- 提高 serving 吞吐
- 提高显存利用率
- 支持 continuous batching
- 支持大规模并发请求

因此，paged attention 是现代 LLM serving 中非常核心的系统概念，也是当前 Project C 在 KV cache 与 attention 实验之后，一个非常自然的后续方向。
