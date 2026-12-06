%%writefile histogram_2d.cu
#include <cuda_runtime.h>
#include <cuda/atomic>
#include <iostream>
#include <vector>
#include <random>

#define NUM_BINS 4

// 结构体：用于内层函数向外层函数传递单次运行的统计结果
struct IterResult {
    float elapsed_ms; // 单次 2D Kernel 耗时 (ms)
    bool passed;      // 校验是否通过
};

// 二维基础直方图 CUDA 内核（无任何优化，显式使用 2D 坐标计算与边界检查）
__global__ void histogram_2d_kernel(const unsigned char* image, unsigned int* bins, 
                                    unsigned int width, unsigned int height) {
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        unsigned int idx = y * width + x;
        unsigned char b = image[idx];
        
        // 0~63 -> 0, 64~127 -> 1, 128~191 -> 2, 192~255 -> 3
        unsigned char bin_idx = b / 64; 
        
        cuda::atomic_ref<unsigned int, cuda::thread_scope_device> bins_ref(bins[bin_idx]);
        bins_ref.fetch_add(1, cuda::memory_order_relaxed);
    }
}

// 内层函数：每次生成全新随机数据、重新申请显存、无预热仅测一次 2D Kernel 耗时，去除 Cache 影响
IterResult runSingleHistogram2DIter(unsigned int width, unsigned int height, 
                                    dim3 gridDim, dim3 blockDim, std::mt19937& gen) {
    unsigned int N = width * height;
    size_t img_bytes = N * sizeof(unsigned char);
    size_t bin_bytes = NUM_BINS * sizeof(unsigned int);

    // 1. Host 内存分配并生成 0~255 随机数据，计算 CPU 参考答案
    std::vector<unsigned char> h_image(N);
    std::vector<unsigned int> h_bins_cpu(NUM_BINS, 0);
    std::vector<unsigned int> h_bins_gpu(NUM_BINS, 0);

    std::uniform_int_distribution<int> dist(0, 255);
    for (unsigned int i = 0; i < N; ++i) {
        unsigned char val = static_cast<unsigned char>(dist(gen));
        h_image[i] = val;
        h_bins_cpu[val / 64]++;
    }

    // 2. Device 显存全新分配（避免复用显存导致 L2 Cache 残留）
    unsigned char* d_image = nullptr;
    unsigned int* d_bins = nullptr;
    cudaMalloc(&d_image, img_bytes);
    cudaMalloc(&d_bins, bin_bytes);

    // 3. 数据拷贝与清零（不计入 Kernel 时间）
    cudaMemcpy(d_image, h_image.data(), img_bytes, cudaMemcpyHostToDevice);
    cudaMemset(d_bins, 0, bin_bytes);

    // 4. 创建计时器，无预热直接计时单次 2D Kernel 执行
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    histogram_2d_kernel<<<gridDim, blockDim>>>(d_image, d_bins, width, height);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);

    // 5. 拷贝回 Host 并校验结果
    cudaMemcpy(h_bins_gpu.data(), d_bins, bin_bytes, cudaMemcpyDeviceToHost);

    bool ok = true;
    for (int b = 0; b < NUM_BINS; ++b) {
        if (h_bins_gpu[b] != h_bins_cpu[b]) {
            ok = false;
            break;
        }
    }

    // 6. 释放显存与事件资源
    cudaFree(d_image);
    cudaFree(d_bins);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return {ms, ok};
}

// 外层函数：多次调用内层函数，汇总结构体数据求平均值并打印报告
void testHistogram2D(unsigned int width, unsigned int height, int iterations = 20) {
    unsigned int N = width * height;

    // 二维 Block 与 Grid 配置 (每个 Block 16x16 = 256 线程)
    dim3 blockDim(16, 16);
    dim3 gridDim((width + blockDim.x - 1) / blockDim.x, 
                 (height + blockDim.y - 1) / blockDim.y);

    std::random_device rd;
    std::mt19937 gen(rd());

    double total_ms = 0.0;
    bool all_success = true;

    for (int iter = 0; iter < iterations; ++iter) {
        IterResult res = runSingleHistogram2DIter(width, height, gridDim, blockDim, gen);
        total_ms += res.elapsed_ms;
        if (!res.passed) {
            all_success = false;
        }
    }

    float avg_ms = static_cast<float>(total_ms / iterations);

    // 计算有效带宽 (Effective Bandwidth)
    // 每个像素读 1 字节，加上写出 4 个 bin (16 字节)
    double total_bytes = static_cast<double>(N) * sizeof(unsigned char) + NUM_BINS * sizeof(unsigned int);
    double bandwidth = (total_bytes / (avg_ms * 1e-3)) / 1e9;

    // 打印结果
    std::cout << "========================================\n";
    std::cout << "2D测试规格: " << width << " x " << height << " (总像素 N = " << N << ")\n";
    std::cout << "Grid配置: (" << gridDim.x << ", " << gridDim.y << "), Block配置: (16, 16)\n";
    std::cout << "结果校验: " << (all_success ? "成功 (PASS)" : "失败 (FAIL)") << "\n";
    std::cout << "平均耗时: " << avg_ms << " ms\n";
    std::cout << "有效带宽: " << bandwidth << " GB/s\n";
    std::cout << "========================================\n";
}

int main() {
    // 测试不同的二维图像尺寸（保持总数据量与一维测试对应）
    testHistogram2D(512, 160);   // N = 81,920
    testHistogram2D(512, 320);   // N = 163,840
    testHistogram2D(512, 480);   // N = 245,760
    testHistogram2D(512, 640);   // N = 327,680
    testHistogram2D(512, 960);   // N = 491,520
    testHistogram2D(1024, 640);  // N = 655,360
    testHistogram2D(1024, 960);  // N = 983,040
    testHistogram2D(1024, 1280); // N = 1,310,720
    return 0;
}