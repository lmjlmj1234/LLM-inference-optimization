#include <cuda_runtime.h>// CUDA运行时API
#include <iostream> // C++标准输入输出
#include <vector> // C++动态数组
#include <cmath> // 数学函数（fabs）
#include <cstdlib>// 标准库（exit）
//错误检查宏。每次调用CUDA函数时自动检查是否出错。
#define CUDA_CHECK(cmd)                                                     \
    do {                                                                    \
        cudaError_t e = cmd;                                                \
        if (e != cudaSuccess) {                                             \
            std::cerr << "CUDA error: " << cudaGetErrorString(e)            \
                      << " at " << __FILE__ << ":" << __LINE__ << "\n";     \
            std::exit(EXIT_FAILURE);                                        \
        }                                                                   \
    } while (0)
// CUDA Kernel函数，由CPU调用，在GPU上执行
__global__ void vector_add_kernel(const float* a, const float* b, float* c, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x; //关键！计算当前线程负责的数组索引
//    blockIdx.x：当前block的索引（从0开始）
//blockDim.x：每个block的线程数
//threadIdx.x：当前线程在block内的索引（0到blockDim.x-1）
    
    if (idx < n) { //边界检查，防止越界访问
        c[idx] = a[idx] + b[idx]; //每个线程负责一个数组元素的加法
    }
}

//CPU： 1,048,576次加法依次执行
//GPU： 1,048,576次加法同时执行（理论上快100万倍！）



void cpu_vector_add(const std::vector<float>& a,
                    const std::vector<float>& b,
                    std::vector<float>& c) {
    int n = static_cast<int>(a.size());
    for (int i = 0; i < n; ++i) {
        c[i] = a[i] + b[i];
    }
}

int main() {
    const int N = 1 << 20; // 1,048,576
    const size_t bytes = N * sizeof(float);
    //h_ 前缀：host（CPU）内存
   //d_ 前缀：device（GPU）内存
    std::vector<float> h_a(N), h_b(N), h_c_gpu(N, 0.0f), h_c_cpu(N, 0.0f);

    for (int i = 0; i < N; ++i) {
        h_a[i] = 0.1f * i;  // a = [0.0, 0.1, 0.2, ..., 104857.5]
        h_b[i] = 0.2f * i; // b = [0.0, 0.2, 0.4, ..., 209715.0]
    }
    //在GPU上分配内存
    float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_c, bytes));
    // 把数据从CPU拷贝到GPU
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), bytes, cudaMemcpyHostToDevice));

    const int block_size = 256; //每个block包含256个线程
    const int grid_size = (N + block_size - 1) / block_size; //grid_size = 4096：创建4096个blocks

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    //<<<grid_size, block_size>>>：CUDA特有的kernel启动语法
    vector_add_kernel<<<grid_size, block_size>>>(d_a, d_b, d_c, N); //总共1,048,576个线程同时执行vector_add_kernel函数
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop)); //同步等待GPU完成所有操作， 会阻塞CPU，直到GPU完成所有操作。

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

    CUDA_CHECK(cudaMemcpy(h_c_gpu.data(), d_c, bytes, cudaMemcpyDeviceToHost)); //把结果从GPU拷贝回CPU

    cpu_vector_add(h_a, h_b, h_c_cpu);
    // 对比验证
    float max_diff = 0.0f;
    for (int i = 0; i < N; ++i) {
        float diff = std::fabs(h_c_gpu[i] - h_c_cpu[i]);
        if (diff > max_diff) max_diff = diff;
    }

    std::cout << "Vector Add CUDA Demo";
    std::cout << "N = " << N << "\n";
    std::cout << "Kernel time = " << ms << " ms";
    std::cout << "Sample outputs:\n";
    for (int i = 0; i < 5; ++i) {
        std::cout << "  c[" << i << "] = " << h_c_gpu[i] << "\n";
    }
    std::cout << "Max diff = " << max_diff << "\n";

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));

    return 0;
}
