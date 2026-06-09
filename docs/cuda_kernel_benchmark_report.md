# C5. Low-Level GPU Kernel Optimization Study (CUDA on NVIDIA)
由于当前机器为 NVIDIA + WSL2，无法运行 HIP/ROCm，因此 C5 从原计划的 HIP kernel optimization 调整为 CUDA-based low-level GPU kernel optimization。通过 vector add 和 matrix multiplication 两个 toy kernel，完成了 GPU kernel 编写、correctness check、timing 和 naive vs tiled 优化对比。其中 tiled matmul 相比 naive matmul 获得约 247 倍加速，验证了 shared memory 数据复用对 kernel 性能的重要作用。


## Motivation
The original C5 plan targeted HIP kernel optimization on the ROCm stack. However, the current development environment is NVIDIA GPU + WSL2, without ROCm/HIP toolchain support (`hipcc` and `/opt/rocm` are unavailable). Therefore, this stage was adapted into a CUDA-based low-level GPU kernel optimization study while preserving the same core learning objectives:
- understand GPU kernel programming;
- validate CPU/GPU correctness;
- benchmark kernel performance;
- compare naive and optimized implementations.

## Deliverables
- `cuda_kernels/vector_add.cu`
- `cuda_kernels/matmul_compare.cu`

## 1. Vector Add
### Goal
A minimal CUDA kernel to verify:
- memory allocation and copy,
- kernel launch,
- correctness checking,
- basic timing.

### Result
- Kernel time: `_137.933__ ms`
- Max diff vs CPU: `_0__`

### Notes
The vector-add example mainly served as a warm-up to confirm the CUDA toolchain and runtime path.

## 2. Matrix Multiplication
### Goal
Compare:
- naive global-memory matmul
- tiled shared-memory matmul

### Kernel Designs
#### Naive matmul
Each thread computes one output element `C[row, col]` by directly reading from global memory in the inner loop.

#### Tiled matmul
A and B sub-tiles are loaded into shared memory, reused within the block, and synchronized with `__syncthreads()`. This reduces repeated global-memory traffic.

### Experiment Shape
- `M = 512`
- `N = 512`
- `K = 512`

### Result
- Naive kernel time: `__1.4_ ms` 首次运行存在明显热启动初始化影响=83ms，所以复跑很重要
- Tiled kernel time: `__0.336_ ms`大约  3.6X~4.6X 倍加速
- Naive max diff vs CPU: `_0__`
- Tiled max diff vs CPU: `_0_`


这说明：

naive 版本
每个线程直接从 global memory 反复取数据
数据复用差
内存访问开销大
性能低


tiled 版本
先把 A、B 的 tile 载入 shared memory
block 内线程复用数据
减少重复的 global memory 读取
性能大幅提升



### Observation
The tiled implementation is expected to outperform the naive implementation because shared memory improves data reuse and reduces repeated global-memory access.

## Key Learnings
1. CUDA and HIP share a very similar execution model:
   - `__global__`
   - `threadIdx`
   - `blockIdx`
   - `blockDim`
2. Correctness validation against a CPU reference is essential before discussing performance.
3. Shared-memory tiling is a classic and important optimization pattern for GPU kernels.
4. This CUDA-based study can later be ported back to HIP if a proper ROCm environment becomes available.

## Conclusion
Although the original HIP-based plan could not be executed in the current NVIDIA/WSL2 environment, the adapted CUDA implementation preserved the educational and experimental intent of C5. It established a practical understanding of low-level GPU kernel structure, timing, correctness validation, and simple optimization.
