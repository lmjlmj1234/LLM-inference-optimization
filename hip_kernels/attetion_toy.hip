 
/*
在 CPU 上准备输入数据
在 GPU 上申请显存
把输入从 CPU 拷到 GPU
启动一个 GPU kernel 去计算 q · k_t
把结果从 GPU 拷回 CPU，并和 CPU 参考结果对比 
*/


#include <hip/hip_runtime.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <cassert>
//错误检查，防止出错后程序继续跑
#define HIP_CHECK(cmd)                                                     \
    do {                                                                   \
        hipError_t e = cmd;                                                \
        if (e != hipSuccess) {                                             \
            std::cerr << "HIP error: " << hipGetErrorString(e)             \
                      << " at " << __FILE__ << ":" << __LINE__ << "\n";    \
            std::exit(EXIT_FAILURE);                                       \
        }                                                                  \
    } while (0)

/*
Toy attention kernel:
Given
  q: [D]
  k: [T, D]
Compute
  scores[t] = dot(q, k[t])

This is one core sub-step of attention: QK^T.
Not optimized, just a minimal HIP deliverable for study/demo.
*/

// __global__ 的函数是在 GPU 上由很多线程并行跑的。来自于<hip/hip_runtime.h>
__global__ void qk_dot_kernel(
    const float* q,      // [D]，这是 GPU 上的 query 数组指针，shape 逻辑上是 [D]
    const float* k,      // [T, D]这是 GPU 上的 key 数组指针，shape 逻辑上是 [T, D]，但实际在内存里是拉平的一维数组。
    float* scores,       // [T]，输出数组，长度是 T
    int T,
    int D
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;// 这一行是关键！计算当前线程负责哪个token
     // 边界检查，防止越界（T个token同时计算，理论上只需要D次乘法的时间（并行））
    if (t < T) {
        float sum = 0.0f;
        for (int i = 0; i < D; ++i) {
            sum += q[i] * k[t * D + i];
        }
        scores[t] = sum;
    }
}
//CPU参考实现（用于对比验证）
void cpu_qk_dot(
    const std::vector<float>& q,
    const std::vector<float>& k,
    std::vector<float>& scores,
    int T,
    int D
) {
    for (int t = 0; t < T; ++t) {
        float sum = 0.0f;
        for (int i = 0; i < D; ++i) {
            sum += q[i] * k[t * D + i];
        }
        scores[t] = sum;
    }
}

int main() {
    // Example sizes
    const int T = 8;   // sequence length
    const int D = 16;  // head dimension
    // CPU内存（host memory）
    std::vector<float> h_q(D);
    std::vector<float> h_k(T * D);
    std::vector<float> h_scores_gpu(T, 0.0f); // GPU结果: [8]
    std::vector<float> h_scores_cpu(T, 0.0f);

    // Initialize with simple deterministic values
    // 初始化数据（简单规律，方便验证）
    for (int i = 0; i < D; ++i) {
        h_q[i] = 0.1f * (i + 1);
    }
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < D; ++i) {
            h_k[t * D + i] = 0.01f * (t + 1) * (i + 1);
        }
    }

    // Device memory 在GPU上申请显存
    float* d_q = nullptr;
    float* d_k = nullptr;
    float* d_scores = nullptr;
    // 在GPU上分配内存（device memory）
    HIP_CHECK(hipMalloc(&d_q, D * sizeof(float)));  // 16个float
    HIP_CHECK(hipMalloc(&d_k, T * D * sizeof(float))); // 128个float
    HIP_CHECK(hipMalloc(&d_scores, T * sizeof(float)));  // 8个float
    // 把数据从CPU拷贝到GPU
    HIP_CHECK(hipMemcpy(d_q, h_q.data(), D * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_k, h_k.data(), T * D * sizeof(float), hipMemcpyHostToDevice));

    // Launch kernel
    const int block_size = 256;  // 每个block 256个线程
    const int grid_size = (T + block_size - 1) / block_size; // = 1
 
    hipLaunchKernelGGL(
        qk_dot_kernel, // 要执行的kernel函数
        dim3(grid_size), // grid配置: 1个block
        dim3(block_size), // block配置: 256个线程
        0, // 共享内存大小（这里不用）
        0,  // stream（这里用默认流）
        d_q, // 参数1: query指针
        d_k, // 参数2: keys指针
        d_scores, // 参数3: 输出指针
        T,
        D
    );

    HIP_CHECK(hipGetLastError());  // 检查kernel是否有错误
    HIP_CHECK(hipDeviceSynchronize());// 等待GPU完成所有计算

    // Copy results back
    HIP_CHECK(hipMemcpy(h_scores_gpu.data(), d_scores, T * sizeof(float), hipMemcpyDeviceToHost));

    // CPU reference
    cpu_qk_dot(h_q, h_k, h_scores_cpu, T, D);

    // Validate 对比验证
    float max_diff = 0.0f;
    for (int t = 0; t < T; ++t) {
        float diff = std::fabs(h_scores_gpu[t] - h_scores_cpu[t]);
        if (diff > max_diff) max_diff = diff;
    }
    // 打印结果
    std::cout << "Toy attention kernel: compute QK^T scores for one query";

    std::cout << "Shape: q=[" << D << "], k=[" << T << "," << D << "]\n";
    std::cout << "Output scores:\n";
    for (int t = 0; t < T; ++t) {
        std::cout << "  t=" << t
                  << "  gpu=" << h_scores_gpu[t]
                  << "  cpu=" << h_scores_cpu[t]
                  << "\n";
    }
    std::cout << "Max diff = " << max_diff << "\n";    // 如果max_diff很小（比如<1e-5），说明GPU计算正确！
    //释放GPU内存
    hipFree(d_q);
    hipFree(d_k);
    hipFree(d_scores);

    return 0;
}
