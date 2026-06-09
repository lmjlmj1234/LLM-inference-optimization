#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <algorithm>

#define CUDA_CHECK(cmd)                                                     \
    do {                                                                    \
        cudaError_t e = cmd;                                                \
        if (e != cudaSuccess) {                                             \
            std::cerr << "CUDA error: " << cudaGetErrorString(e)            \
                      << " at " << __FILE__ << ":" << __LINE__ << "\n";     \
            std::exit(EXIT_FAILURE);                                        \
        }                                                                   \
    } while (0)
// 定义分块大小。在分块优化版本中，使用16×16的块来提高性能。每个block 16×16 = 256个线程
static constexpr int TILE = 16;
// 朴素矩阵乘法Kernel
__global__ void matmul_naive_kernel(
    const float* A, const float* B, float* C,
    int M, int N, int K
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y; //计算当前线程负责的输出矩阵行索引
    int col = blockIdx.x * blockDim.x + threadIdx.x; //计算当前线程负责的输出矩阵列索引

    if (row < M && col < N) { //边界检查
        float sum = 0.0f;
        for (int e = 0; e < K; ++e) {
            sum += A[row * K + e] * B[e * N + col];
                //     ↑ 每次乘法，都会访问全局内存   ↑ 每次乘法，都会访问全局内存，一个输出有512次全局内存访问
        }
        C[row * N + col] = sum;
    }
}

//具体例子：M=512, N=512, K=512, TILE=16
//dim3 block(TILE, TILE);  // 16×16 = 256个线程/块
//dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
// grid = (32, 32) 因为 512/16=32
//所以：32×32 = 1024个blocks，每个block 16×16 = 256个线程
//总线程数： 1024 × 256 = 262,144个线程
//输出矩阵大小： 512 × 512 = 262,144个元素
//完美匹配！ 每个线程负责一个输出元素。
//每个线程内部做了什么？
// 线程局部变量
//int row = 3;
//int col = 5;

// 计算 C[3][5] = A[3][:] · B[:][5]
//float sum = 0.0f;

// 循环K=512次
//sum += A[3*512 + 0]   * B[0*512 + 5]    // 第1维
//sum += A[3*512 + 1]   * B[1*512 + 5]    // 第2维
//sum += A[3*512 + 2]   * B[2*512 + 5]    // 第3维
//...
//sum += A[3*512 + 511] * B[511*512 + 5]  // 第512维

//C[3*512 + 5] = sum;  // 存储结果
//A矩阵：访问 A[3][0], A[3][1], ..., A[3][511]  (连续)
//B矩阵：访问 B[0][5], B[1][5], ..., B[511][5]  (跨行，不连续！)
//问题： B矩阵的访问是不连续的，导致缓存效率低！


//分块优化矩阵乘法Kernel
//核心思想：使用Shared Memory（共享内存）

//Shared Memory特点：
//比全局内存快100倍
//同一个block内的所有线程共享
//大小有限（通常48KB）

__global__ void matmul_tiled_kernel(
    const float* A, const float* B, float* C,
    int M, int N, int K
) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;

    float sum = 0.0f;

    for (int t = 0; t < (K + TILE - 1) / TILE; ++t) { //t=0,1,2,...,31 (共32次)
        int a_col = t * TILE + threadIdx.x;
        int b_row = t * TILE + threadIdx.y;
        //假设计算C[0:15][0:15]这个16×16的块
        // 加载第一个tile到shared memory
        /*
        t=0:
        从A加载: A[0:15][0:15]  → As[0:15][0:15]
        从B加载: B[0:15][0:15]  → Bs[0:15][0:15]
        
        Block内256个线程协作：
        线程(0,0): 读取 A[0][0]   → As[0][0]
        线程(0,1): 读取 A[0][1]   → As[0][1]
        ...
        线程(15,15): 读取 A[15][15] → As[15][15]
        
        同时：
        线程(0,0): 读取 B[0][0]   → Bs[0][0]
        线程(0,1): 读取 B[0][1]   → Bs[0][1]
        ...
        线程(15,15): 读取 B[15][15] → Bs[15][15]*/



        if (row < M && a_col < K)
            As[threadIdx.y][threadIdx.x] = A[row * K + a_col]; // ← 全局内存访问
        else
            As[threadIdx.y][threadIdx.x] = 0.0f;

        if (b_row < K && col < N)
            Bs[threadIdx.y][threadIdx.x] = B[b_row * N + col]; // ← 全局内存访问
        else
            Bs[threadIdx.y][threadIdx.x] = 0.0f;

        __syncthreads();  // 等待所有线程完成加载


        for (int e = 0; e < TILE; ++e) {
            sum += As[threadIdx.y][e] * Bs[e][threadIdx.x]; //在shared memory中计算部分和
        }

        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}
/*
版本	全局内存访问	Shared Memory访问	总访问	性能
朴素版本	1024次	0次	1024次	慢
分块优化	64次（32个块+32个块）	512次	576次	快4倍
*/

void cpu_matmul(
    const std::vector<float>& A,
    const std::vector<float>& B,
    std::vector<float>& C,
    int M, int N, int K
) {
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (int e = 0; e < K; ++e) {
                sum += A[i * K + e] * B[e * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

float max_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float diff = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        diff = std::max(diff, std::fabs(a[i] - b[i]));
    }
    return diff;
}
//封装kernel执行和计时逻辑，避免重复代码。
float run_kernel_and_time(
    void (*launch_func)(const float*, const float*, float*, int, int, int),
    const float* d_A, const float* d_B, float* d_C,
    int M, int N, int K
) {
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    launch_func(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return ms;
}

void launch_naive(const float* d_A, const float* d_B, float* d_C, int M, int N, int K) {
    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    matmul_naive_kernel<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
}

void launch_tiled(const float* d_A, const float* d_B, float* d_C, int M, int N, int K) {
    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    matmul_tiled_kernel<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
}

int main() {
    const int M = 512;
    const int N = 512;
    const int K = 512;

    const size_t bytes_A = M * K * sizeof(float);
    const size_t bytes_B = K * N * sizeof(float);
    const size_t bytes_C = M * N * sizeof(float);

    std::vector<float> h_A(M * K), h_B(K * N);
    std::vector<float> h_C_cpu(M * N, 0.0f);
    std::vector<float> h_C_naive(M * N, 0.0f);
    std::vector<float> h_C_tiled(M * N, 0.0f);

    for (int i = 0; i < M * K; ++i) h_A[i] = 0.001f * (i % 100);
    for (int i = 0; i < K * N; ++i) h_B[i] = 0.002f * (i % 100);

    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, bytes_A));
    CUDA_CHECK(cudaMalloc(&d_B, bytes_B));
    CUDA_CHECK(cudaMalloc(&d_C, bytes_C));

    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), bytes_A, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), bytes_B, cudaMemcpyHostToDevice));
    //行CPU参考
    std::cout << "Running CPU matmul reference...\n";
    cpu_matmul(h_A, h_B, h_C_cpu, M, N, K);
    //运行朴素CUDA版本
    std::cout << "Running naive CUDA matmul...\n";
    float naive_ms = run_kernel_and_time(launch_naive, d_A, d_B, d_C, M, N, K);
    CUDA_CHECK(cudaMemcpy(h_C_naive.data(), d_C, bytes_C, cudaMemcpyDeviceToHost));
    //运行分块优化CUDA版本
    std::cout << "Running tiled CUDA matmul...\n";
    float tiled_ms = run_kernel_and_time(launch_tiled, d_A, d_B, d_C, M, N, K);
    CUDA_CHECK(cudaMemcpy(h_C_tiled.data(), d_C, bytes_C, cudaMemcpyDeviceToHost));

    float diff_naive = max_diff(h_C_naive, h_C_cpu);
    float diff_tiled = max_diff(h_C_tiled, h_C_cpu);

    std::cout << "\nMatmul Compare CUDA Demo";
    std::cout << "Shape: A[" << M << "," << K << "], B[" << K << "," << N << "]\n";
    std::cout << "Naive kernel time = " << naive_ms << " ms";
    std::cout << "Tiled kernel time = " << tiled_ms << " ms";
    std::cout << "Naive max diff = " << diff_naive << "\n";
    std::cout << "Tiled max diff = " << diff_tiled << "\n";

    std::cout << "Sample outputs:\n";
    for (int i = 0; i < 5; ++i) {
        std::cout << "  cpu=" << h_C_cpu[i]
                  << "  naive=" << h_C_naive[i]
                  << "  tiled=" << h_C_tiled[i]
                  << "\n";
    }

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));

    return 0;
}
