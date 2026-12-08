%%writefile histogram_2d.cu
#include <cuda_runtime.h>
#include <cuda/atomic>
#include <iostream>
#include <vector>
#include <random>

// 开关
#define TEST 3

// 数据参数
#define NUM_BINS 4
#define BLOCK_ROW 8
#define BLOCK_COL 32
#define WARP_COUNT BLOCK_ROW*BLOCK_COL/32   // 线程块内 warp的个数
#define WARP_ROW 32/BLOCK_COL   // 一个warp几行, 没用

// 结构体：用于内层函数向外层函数传递单次运行的统计结果
struct IterResult {
    float elapsed_ms; // 单次 2D Kernel 耗时 (ms)
    bool passed;      // 校验是否通过
};

// CASE 0：二维基础直方图 CUDA 内核（直接操作全局内存 G 的 bin）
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

// CASE 1：引入共享内存 S 的 bin，降低全局原子冲突
__global__ void histogram_2d_kernel_1(const unsigned char* image, unsigned int* bins, 
                                      unsigned int width, unsigned int height) {
    // 1. 声明当前线程块独享的 Shared Memory (S 的 bin)
    __shared__ unsigned int s_bins[NUM_BINS];

    // 线程块内的一维线性编号，用于初始化
    unsigned int tid = threadIdx.y * blockDim.x + threadIdx.x;

    // 2. 初始化共享内存 S 的 bin（前 4 个线程负责清零即可）
    if (tid < NUM_BINS) {
        s_bins[tid] = 0;
    }
    __syncthreads(); // 确保清零完成后，所有线程再开始统计

    // 3. 计算全局二维坐标并统计到共享内存 S 中（对应图中的红线）
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        unsigned int idx = y * width + x;
        unsigned char b = image[idx];
        unsigned char bin_idx = b / 64;

        // 注意：这里作用域改为 thread_scope_block，仅在当前 Block 的 Shared Memory 内做原子加
        cuda::atomic_ref<unsigned int, cuda::thread_scope_block> s_bins_ref(s_bins[bin_idx]);
        s_bins_ref.fetch_add(1, cuda::memory_order_relaxed);
    }

    // 4. 块内同步，等待当前线程块的所有像素统计完毕
    __syncthreads();

    // 5. 将共享内存 S 的结果累加到全局内存 G 的 bin 中（对应图中的紫线，每个 Block 仅产生 NUM_BINS 次全局原子操作）
    if (tid < NUM_BINS) {
        unsigned int count = s_bins[tid];
        if (count > 0) { // 如果该 bin 有数据再发起全局原子操作，进一步减少无效访存
            cuda::atomic_ref<unsigned int, cuda::thread_scope_device> g_bins_ref(bins[tid]);
            g_bins_ref.fetch_add(count, cuda::memory_order_relaxed);
        }
    }
}

// CASE 2：每个 Warp 拥有独立的 Shared Memory 行，同步后执行列归约并原子加到全局内存
__global__ void histogram_2d_kernel_2(const unsigned char* image, unsigned int* bins, 
                                      unsigned int width, unsigned int height) {
    // 使用宏设置 [WARP_COUNT][NUM_BINS] 大小的 shared 数组
    __shared__ unsigned int s_bins[WARP_COUNT][NUM_BINS];

    unsigned int tid = threadIdx.y * blockDim.x + threadIdx.x;
    unsigned int warp_id = tid / 32;

    // 1. 初始化二维 shared 数组
    if (tid < WARP_COUNT * NUM_BINS) {
        s_bins[tid / NUM_BINS][tid % NUM_BINS] = 0;
    }
    __syncthreads();

    // 2. 各线程统计像素，写入各自所属 Warp 的那一行 s_bins[warp_id]
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        unsigned int idx = y * width + x;
        unsigned char b = image[idx];
        unsigned char bin_idx = b / 64;

        cuda::atomic_ref<unsigned int, cuda::thread_scope_block> s_bins_ref(s_bins[warp_id][bin_idx]);
        s_bins_ref.fetch_add(1, cuda::memory_order_relaxed);
    }

    // 3. 块内同步，等待所有 Warp 完成局部统计
    __syncthreads();

    // 4. 列归约：前 NUM_BINS 个线程分别对各列（对应各个 bin）纵向求和，并原子累加到全局 bins
    if (tid < NUM_BINS) {
        unsigned int sum = 0;
        #pragma unroll
        for (int w = 0; w < WARP_COUNT; ++w) {
            sum += s_bins[w][tid];
        }
        if (sum > 0) {
            cuda::atomic_ref<unsigned int, cuda::thread_scope_device> g_bins_ref(bins[tid]);
            g_bins_ref.fetch_add(sum, cuda::memory_order_relaxed);
        }
    }
}

// CASE 3：利用 Warp 级原语 (__match_any_sync / __popc / __ffs) 消除 Warp 内冲突，无原子写入 Shared Memory
__global__ void histogram_2d_kernel_3(const unsigned char* image, unsigned int* bins, 
                                      unsigned int width, unsigned int height) {
    // 沿用 CASE 2 的 [WARP_COUNT][NUM_BINS] 二维共享内存数组
    __shared__ unsigned int s_bins[WARP_COUNT][NUM_BINS];

    unsigned int tid = threadIdx.y * blockDim.x + threadIdx.x;
    unsigned int warp_id = tid / 32;
    unsigned int lane_id = tid % 32; // 当前线程在 Warp 内的编号 (0~31)

    // 1. 初始化二维 shared 数组
    if (tid < WARP_COUNT * NUM_BINS) {
        s_bins[tid / NUM_BINS][tid % NUM_BINS] = 0;
    }
    __syncthreads();

    // 2. 读取像素并计算所属的 bin_idx
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
    bool valid = (x < width && y < height);

    unsigned int bin_idx = 0;
    if (valid) {
        unsigned int idx = y * width + x;
        bin_idx = image[idx] / 64;
    }

    // 3. 获取当前 Warp 内有效线程的掩码（防止图像尺寸非 Block 整数倍时越界线程混入统计）
    unsigned int active_mask = __ballot_sync(0xFFFFFFFF, valid);

    if (valid) {
        // 找出当前 Warp 内所有与自己 bin_idx 相同的有效线程掩码
        unsigned int match_mask = __match_any_sync(active_mask, bin_idx);

        // 统计有多少个线程命中了同一个 bin
        unsigned int count = __popc(match_mask);

        // 找出掩码最右侧为 1 的线程（即最小的 lane_id）作为当前组的“队长”
        unsigned int leader = __ffs(match_mask) - 1;

        // 只有队长线程去写当前 Warp 专属的 s_bins[warp_id][bin_idx]
        // 同一 Warp 内相同 bin 的冲突已完全消除，且不同 Warp 隔离在各自的行中，无需任何原子操作
        if (lane_id == leader) {
            s_bins[warp_id][bin_idx] = count;
        }
    }

    // 4. 块内同步，等待所有 Warp 的局部统计结果写入完成
    __syncthreads();

    // 5. 列归约：纵向累加各 Warp 的统计结果，最后原子累加到全局 bins
    if (tid < NUM_BINS) {
        unsigned int sum = 0;
        #pragma unroll
        for (int w = 0; w < WARP_COUNT; ++w) {
            sum += s_bins[w][tid];
        }
        if (sum > 0) {
            cuda::atomic_ref<unsigned int, cuda::thread_scope_device> g_bins_ref(bins[tid]);
            g_bins_ref.fetch_add(sum, cuda::memory_order_relaxed);
        }
    }
}

// 内层函数：每次生成全新随机数据、重新申请显存、无预热仅测一次 2D Kernel 耗时，去除 Cache 影响
IterResult runSingleHistogram2DIter(unsigned int width, unsigned int height, 
                                    dim3& gridDim, dim3& blockDim, std::mt19937& gen) {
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
    #if (TEST==0)
    histogram_2d_kernel<<<gridDim, blockDim>>>(d_image, d_bins, width, height);
    #elif (TEST==1)
    histogram_2d_kernel_1<<<gridDim, blockDim>>>(d_image, d_bins, width, height);
    #elif (TEST==2)
    histogram_2d_kernel_2<<<gridDim, blockDim>>>(d_image, d_bins, width, height);
    #elif (TEST==3)
    histogram_2d_kernel_3<<<gridDim, blockDim>>>(d_image, d_bins, width, height);
    #endif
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
    dim3 blockDim(BLOCK_COL, BLOCK_ROW);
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