#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <cmath>

#define THREAD_COARSENING 1 // 粗化开关
#define SINGLE 0            // 粗化4 则0, 粗化8 则1
#define EIGHTERROR 1        // 测试不符合合并的粗化8, 开启时必须开粗化且粗化8

#if THREAD_COARSENING
#if SINGLE
__global__ void vectorAdd(const float* A, const float* B, float* C, int N) {
    // idx4 是当前线程在 float4 视角下的全局索引
    int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    // idx 是转换回 float 视角下的全局起始索引
    int idx = idx4 * 4; 

    // 保证读取 4 个连续元素不越界
    if (idx + 3 < N) {
        // 核心：强制类型转换，一次性拉取 128-bit (16字节) 的数据
        float4 a4 = *reinterpret_cast<const float4*>(&A[idx]);
        float4 b4 = *reinterpret_cast<const float4*>(&B[idx]);
        
        float4 c4;
        c4.x = a4.x + b4.x;
        c4.y = a4.y + b4.y;
        c4.z = a4.z + b4.z;
        c4.w = a4.w + b4.w;
        
        // 完美合并写出
        *reinterpret_cast<float4*>(&C[idx]) = c4;
    } else {
        // 处理尾部剩余元素（如果 N 不是 4 的倍数，保底逻辑）
        for (int i = idx; i < N; ++i) {
            C[i] = A[i] + B[i];
        }
    }
}
#else
__global__ void vectorAdd(const float* A, const float* B, float* C, int N) {
        // 全局线程 ID
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    // 整个 Grid 的线程总数 (步长)
    int T = gridDim.x * blockDim.x; 

    // 第一批 float4 的索引
    int idx_1 = tid;
    // 第二批 float4 的索引（偏移一整个 Grid 的线程数）
    int idx_2 = tid + T; 

    // 换算回 float 的索引
    int i1 = idx_1 * 4;
    int i2 = idx_2 * 4;

    // 确保两批都不越界（因为你测试的都是 2 的倍数，这个条件基本稳过）
    if (i2 + 3 < N) {
        // 1. 第一批连续加载（完美合并）
        float4 a4_0 = *reinterpret_cast<const float4*>(&A[i1]);
        float4 b4_0 = *reinterpret_cast<const float4*>(&B[i1]);
        // 2. 第二批连续加载（完美合并）
        float4 a4_1 = *reinterpret_cast<const float4*>(&A[i2]);
        float4 b4_1 = *reinterpret_cast<const float4*>(&B[i2]);
        
        float4 c4_0, c4_1;
        c4_0.x = a4_0.x + b4_0.x; c4_0.y = a4_0.y + b4_0.y; 
        c4_0.z = a4_0.z + b4_0.z; c4_0.w = a4_0.w + b4_0.w;
        
        c4_1.x = a4_1.x + b4_1.x; c4_1.y = a4_1.y + b4_1.y; 
        c4_1.z = a4_1.z + b4_1.z; c4_1.w = a4_1.w + b4_1.w;
        
        // 完美合并写回
        *reinterpret_cast<float4*>(&C[i1]) = c4_0;
        *reinterpret_cast<float4*>(&C[i2]) = c4_1;
    } else if (i1 + 3 < N) {
        // 兜底逻辑：处理仅剩第一批有效的情况
        float4 a4 = *reinterpret_cast<const float4*>(&A[i1]);
        float4 b4 = *reinterpret_cast<const float4*>(&B[i1]);
        float4 c4;
        c4.x = a4.x + b4.x; c4.y = a4.y + b4.y; 
        c4.z = a4.z + b4.z; c4.w = a4.w + b4.w;
        *reinterpret_cast<float4*>(&C[i1]) = c4;
    } else {
        // 标量兜底
        for (int i = i1; i < N && i < i1 + 4; ++i) {
            C[i] = A[i] + B[i];
        }
    }
}

__global__ void vectorAdd_err8(const float* A, const float* B, float* C, int N) {
    // idx8 是当前线程在 8 元素视角下的全局索引
    int idx8 = blockIdx.x * blockDim.x + threadIdx.x;
    // idx 是转换回 float 视角下的全局起始索引
    int idx = idx8 * 8; 

    // 保证读取 8 个连续元素不越界
    if (idx + 7 < N) {
        // 一次拉取 32 字节（2 个 float4）
        float4 a4_0 = *reinterpret_cast<const float4*>(&A[idx]);
        float4 a4_1 = *reinterpret_cast<const float4*>(&A[idx + 4]);
        
        float4 b4_0 = *reinterpret_cast<const float4*>(&B[idx]);
        float4 b4_1 = *reinterpret_cast<const float4*>(&B[idx + 4]);
        
        float4 c4_0, c4_1;
        c4_0.x = a4_0.x + b4_0.x; c4_0.y = a4_0.y + b4_0.y; 
        c4_0.z = a4_0.z + b4_0.z; c4_0.w = a4_0.w + b4_0.w;
        
        c4_1.x = a4_1.x + b4_1.x; c4_1.y = a4_1.y + b4_1.y; 
        c4_1.z = a4_1.z + b4_1.z; c4_1.w = a4_1.w + b4_1.w;
        
        // 完美合并写出 32 字节
        *reinterpret_cast<float4*>(&C[idx]) = c4_0;
        *reinterpret_cast<float4*>(&C[idx + 4]) = c4_1;
    } else {
        // 处理尾部剩余元素（保底逻辑）
        for (int i = idx; i < N; ++i) {
            C[i] = A[i] + B[i];
        }
    }
}
#endif
#else
__global__ void vectorAdd(const float* A, const float* B, float* C, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float r0 = A[idx];
        float r1 = B[idx];
        r0 += r1;
        C[idx] = r0;
    }
}
#endif



// 封装一个测试函数，方便测试 2048 和 4096 两个尺寸
void testVectorAdd(int N) {
    size_t bytes = N * sizeof(float);
    
    // 1. Host 内存分配与初始化
    std::vector<float> h_A(N, 1.0f); // 全部填 1.0f
    std::vector<float> h_B(N, 2.0f); // 全部填 2.0f
    std::vector<float> h_C(N, 0.0f); // 结果放这里
    
    // 2. Device 显存分配
    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, bytes);
    cudaMalloc(&d_B, bytes);
    cudaMalloc(&d_C, bytes);
    
    // 3. 将数据从 Host 拷贝到 Device (这部分不计入时间)
    cudaMemcpy(d_A, h_A.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B.data(), bytes, cudaMemcpyHostToDevice);
    
    // 4. 配置 Kernel 启动参数
    int threadsPerBlock = 256;
    #if THREAD_COARSENING
    #if SINGLE
    int blocksPerGrid = (N / 4 + threadsPerBlock - 1) / threadsPerBlock;
    #else
    int blocksPerGrid = (N / 8 + threadsPerBlock - 1) / threadsPerBlock;
    #endif
    #else
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;
    #endif

    // 5. 创建 cudaEvent 测时器
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    // 预热（Warm-up）：防止第一次启动的冷启动开销影响测试
    vectorAdd<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);
    cudaDeviceSynchronize();
    
    // 6. 开始正式计时！
    int iterations = 1000; // 跑 1000 次求平均，消除误差
    cudaEventRecord(start);
    for (int i = 0; i < iterations; i++) {
        #if EIGHTERROR
        vectorAdd_err8<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);
        #else
        vectorAdd<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);
        #endif
    }
    cudaEventRecord(stop);
    
    // 等待 GPU 跑完
    cudaEventSynchronize(stop);
    
    // 7. 计算时间
    float total_ms = 0;
    cudaEventElapsedTime(&total_ms, start, stop);
    float avg_ms = total_ms / iterations;
    
    // 8. 拷贝回 Host 校验（不计入时间）
    cudaMemcpy(h_C.data(), d_C, bytes, cudaMemcpyDeviceToHost);
    
    // 9. 校验结果
    bool success = true;
    for (int i = 0; i < N; i++) {
        if (std::abs(h_C[i] - 3.0f) > 1e-5) {
            success = false;
            break;
        }
    }
    
    // 10. 计算有效带宽 (Effective Bandwidth)
    // 访存量：读 A (4字节) + 读 B (4字节) + 写 C (4字节) = 12 字节/元素
    double total_bytes = (double)N * 12;
    // 带宽 GB/s = 总字节数 / (毫秒 * 1,000,000)
    double bandwidth = (total_bytes / (avg_ms * 1e-3)) / 1e9;
    
    // 打印结果
    std::cout << "========================================\n";
    std::cout << "测试规格 N = " << N << " (Block数量: " << blocksPerGrid << ")\n";
    std::cout << "结果校验: " << (success ? "成功 (PASS)" : "失败 (FAIL)") << "\n";
    std::cout << "平均耗时: " << avg_ms << " ms\n";
    std::cout << "有效带宽: " << bandwidth << " GB/s\n";
    std::cout << "========================================\n";
    
    // 释放资源
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
}

int main() {
    // 直接测试你的目标尺寸
    testVectorAdd(81920);
    testVectorAdd(163840);
    testVectorAdd(245760);
    testVectorAdd(327680);
    testVectorAdd(491520);
    testVectorAdd(655360);
    testVectorAdd(983040);
    testVectorAdd(1310720);
    return 0;
}