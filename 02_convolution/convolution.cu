%%writefile main.cu
#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <cmath>

#define TEST_LEVEL 5
#define PMPP 0
#define BLOCKSIZE_ISMAX 1

#define FILTER_RADIUS 3

// 1. 常量内存必须在全局作用域定义
__constant__ float d_F_const[49];

// 定义返回结果的结构体
struct TestResult
{
    float kernel_ms;  // 仅内核执行时间 (毫秒)
    bool success;     // 校验是否成功
    double bandwidth; // 有效显存带宽 (GB/s)
};

// 2D 卷积 Kernel：直接读取常量内存 d_F_const
__global__ void convolution_2D_basic_kernel(const float *N, float *P,
                                            int width, int height)
{
    int outCol = blockIdx.x * blockDim.x + threadIdx.x;
    int outRow = blockIdx.y * blockDim.y + threadIdx.y;
    float Pvalue = 0.0f;

    for (int fRow = 0; fRow < 7; fRow++)
    {
        for (int fCol = 0; fCol < 7; fCol++)
        {
            int inRow = outRow - 3 + fRow;
            int inCol = outCol - 3 + fCol;
            if (inRow >= 0 && inRow < height &&
                inCol >= 0 && inCol < width)
            {
                Pvalue += d_F_const[fRow * 7 + fCol] * N[inRow * width + inCol];
            }
        }
    }

    if (outRow < height && outCol < width)
    {
        P[outRow * width + outCol] = Pvalue;
    }
}

// 锁死 16*16 线程块规格，利用 Shared Memory 优化的 2D 卷积 (r = 3)
__global__ void convolution_2D_shared_kernel(const float *N, float *P,
                                           int width, int height) {
    // 1. 声明 22x22 的共享内存数组 (16 + 2*3 = 22)
    __shared__ float tile[22][22];

    // 2. 按照你的设计计算搬运坐标
    int after = threadIdx.y & 1;                 // 0 表示 warp 前16线程，1 表示后16线程
    int sCol = after * 16 + threadIdx.x;         // 在 22x22 tile 中的目标列号 (0 ~ 31)
    int sRowBase = threadIdx.y >> 1;             // 在 22x22 tile 中的起始行号 (0 ~ 7)

    // 当前 Block 负责的 22x22 输入区域在全局内存中的左上角起始坐标 (包含 r=3 的 Halo 偏移)
    int blockStartCol = blockIdx.x * 16 - 3;
    int blockStartRow = blockIdx.y * 16 - 3;

    // 3. 分 3 轮将全局内存数据合并搬运到 Shared Memory
    // 只有列号 sCol < 22 的线程参与搬运，其余 10 个线程不做动作以保证合并访存
    if (sCol < 22) {
        int globalCol = blockStartCol + sCol;
        
        // 步长为 8，循环 3 轮覆盖 0~21 行 (0~7, 8~15, 16~21)
        for (int sRow = sRowBase; sRow < 22; sRow += 8) {
            int globalRow = blockStartRow + sRow;
            
            // 全局边界检查：在图像范围内则正常读取，越界（Halo区域超出图像边缘）则补 0.0f
            if (globalRow >= 0 && globalRow < height && 
                globalCol >= 0 && globalCol < width) {
                tile[sRow][sCol] = N[globalRow * width + globalCol];
            } else {
                tile[sRow][sCol] = 0.0f;
            }
        }
    }

    // 4. 块内线程同步，确保 22x22 的数据全部搬运完毕
    __syncthreads();

    // 5. 使用 Shared Memory 进行 7x7 卷积计算
    int outCol = blockIdx.x * 16 + threadIdx.x;
    int outRow = blockIdx.y * 16 + threadIdx.y;

    if (outRow < height && outCol < width) {
        float Pvalue = 0.0f;
        
        // 直接从 tile 中读取数据，中心点偏移为 (threadIdx.y + 3, threadIdx.x + 3)
        // 减去半径 3 后，左上角起点刚好就是 (threadIdx.y, threadIdx.x)
        for (int fRow = 0; fRow < 7; fRow++) {
            for (int fCol = 0; fCol < 7; fCol++) {
                Pvalue += d_F_const[fRow * 7 + fCol] * tile[threadIdx.y + fRow][threadIdx.x + fCol];
            }
        }
        
        P[outRow * width + outCol] = Pvalue;
    }
}

#define BLOCK_DIM 32
#define TILE_DIM (BLOCK_DIM + 2 * FILTER_RADIUS) // 38

// 锁死 32*32 线程块规格，利用 Shared Memory 优化的 2D 卷积
__global__ void convolution_32x32_shared_kernel(const float *N, float *P, int width, int height) {
    // 1. 声明 38x38 的共享内存
    __shared__ float tile[TILE_DIM][TILE_DIM];

    // 当前 Block 负责的输出区域在全局内存中的左上角起点
    int blockStartCol = blockIdx.x * BLOCK_DIM - FILTER_RADIUS;
    int blockStartRow = blockIdx.y * BLOCK_DIM - FILTER_RADIUS;

    // -------------------------------------------------------------------------
    // 2. 完全展开的无循环加载 (1024个线程各司其职，覆盖全部 38*38 = 1444 个格子)
    // -------------------------------------------------------------------------

    // --- 第一部分：主体的 32*32 区域 (所有 1024 个线程都参与) ---
    int r0 = threadIdx.y;
    int c0 = threadIdx.x;
    int gR0 = blockStartRow + r0;
    int gC0 = blockStartCol + c0;
    if (gR0 >= 0 && gR0 < height && gC0 >= 0 && gC0 < width) {
        tile[r0][c0] = N[gR0 * width + gC0];
    } else {
        tile[r0][c0] = 0.0f;
    }

    // --- 第二部分：下方的 6*32 区域 (由 threadIdx.y < 6 的 192 个线程顺手搬运) ---
    if (threadIdx.y < 6) {
        int r1 = threadIdx.y + 32;
        int c1 = threadIdx.x;
        int gR1 = blockStartRow + r1;
        int gC1 = blockStartCol + c1;
        if (gR1 >= 0 && gR1 < height && gC1 >= 0 && gC1 < width) {
            tile[r1][c1] = N[gR1 * width + gC1];
        } else {
            tile[r1][c1] = 0.0f;
        }
    }

    // --- 第三部分：右方的 32*6 区域 (由 threadIdx.x < 6 的 192 个线程顺手搬运) ---
    if (threadIdx.x < 6) {
        int r2 = threadIdx.y;
        int c2 = threadIdx.x + 32;
        int gR2 = blockStartRow + r2;
        int gC2 = blockStartCol + c2;
        if (gR2 >= 0 && gR2 < height && gC2 >= 0 && gC2 < width) {
            tile[r2][c2] = N[gR2 * width + gC2];
        } else {
            tile[r2][c2] = 0.0f;
        }
    }

    // --- 第四部分：右下角的 6*6 区域 (由左上角 6*6 的 36 个线程顺手搬运) ---
    if (threadIdx.y < 6 && threadIdx.x < 6) {
        int r3 = threadIdx.y + 32;
        int c3 = threadIdx.x + 32;
        int gR3 = blockStartRow + r3;
        int gC3 = blockStartCol + c3;
        if (gR3 >= 0 && gR3 < height && gC3 >= 0 && gC3 < width) {
            tile[r3][c3] = N[gR3 * width + gC3];
        } else {
            tile[r3][c3] = 0.0f;
        }
    }

    // 4. 块内线程同步，确保所有数据加载完毕
    __syncthreads();

    // 5. 核心卷积计算：每个线程负责计算一个输出像素
    int outCol = blockIdx.x * 32 + threadIdx.x;
    int outRow = blockIdx.y * 32 + threadIdx.y;

    if (outRow < height && outCol < width) {
        float Pvalue = 0.0f;
        
        // 直接从 tile 中进行 7x7 卷积（计算阶段无任何 if 分支，无边界判断开销）
        for (int fRow = 0; fRow < 7; fRow++) {
            for (int fCol = 0; fCol < 7; fCol++) {
                Pvalue += d_F_const[fRow * 7 + fCol] * tile[threadIdx.y + fRow][threadIdx.x + fCol];
            }
        }
        
        P[outRow * width + outCol] = Pvalue;
    }
}


// ---------------------------------------------------------
// 1. PMPP 风格：16x16 线程块 (OUT_TILE_DIM = 10)
// ---------------------------------------------------------
#define PMPP_16_IN_DIM 16
#define PMPP_16_OUT_DIM (PMPP_16_IN_DIM - 2 * FILTER_RADIUS) // 10

__global__ void convolution_pmpp_16x16_kernel(const float *N, float *P, int width, int height) {
    int col = blockIdx.x * PMPP_16_OUT_DIM + threadIdx.x - FILTER_RADIUS;
    int row = blockIdx.y * PMPP_16_OUT_DIM + threadIdx.y - FILTER_RADIUS;

    __shared__ float N_s[PMPP_16_IN_DIM][PMPP_16_IN_DIM];

    if (row >= 0 && row < height && col >= 0 && col < width) {
        N_s[threadIdx.y][threadIdx.x] = N[row * width + col];
    } else {
        N_s[threadIdx.y][threadIdx.x] = 0.0f;
    }

    __syncthreads();

    int tileCol = threadIdx.x - FILTER_RADIUS;
    int tileRow = threadIdx.y - FILTER_RADIUS;

    if (col >= 0 && col < width && row >= 0 && row < height) {
        if (tileCol >= 0 && tileCol < PMPP_16_OUT_DIM && 
            tileRow >= 0 && tileRow < PMPP_16_OUT_DIM) {
            
            float Pvalue = 0.0f;
            for (int fRow = 0; fRow < 7; fRow++) {
                for (int fCol = 0; fCol < 7; fCol++) {
                    Pvalue += d_F_const[fRow * 7 + fCol] * N_s[tileRow + fRow][tileCol + fCol];
                }
            }
            P[row * width + col] = Pvalue;
        }
    }
}

// ---------------------------------------------------------
// 2. PMPP 风格：32x32 线程块 (OUT_TILE_DIM = 26)
// ---------------------------------------------------------
#define PMPP_32_IN_DIM 32
#define PMPP_32_OUT_DIM (PMPP_32_IN_DIM - 2 * FILTER_RADIUS) // 26

__global__ void convolution_pmpp_32x32_kernel(const float *N, float *P, int width, int height) {
    int col = blockIdx.x * PMPP_32_OUT_DIM + threadIdx.x - FILTER_RADIUS;
    int row = blockIdx.y * PMPP_32_OUT_DIM + threadIdx.y - FILTER_RADIUS;

    __shared__ float N_s[PMPP_32_IN_DIM][PMPP_32_IN_DIM];

    if (row >= 0 && row < height && col >= 0 && col < width) {
        N_s[threadIdx.y][threadIdx.x] = N[row * width + col];
    } else {
        N_s[threadIdx.y][threadIdx.x] = 0.0f;
    }

    __syncthreads();

    int tileCol = threadIdx.x - FILTER_RADIUS;
    int tileRow = threadIdx.y - FILTER_RADIUS;

    if (col >= 0 && col < width && row >= 0 && row < height) {
        if (tileCol >= 0 && tileCol < PMPP_32_OUT_DIM && 
            tileRow >= 0 && tileRow < PMPP_32_OUT_DIM) {
            
            float Pvalue = 0.0f;
            for (int fRow = 0; fRow < 7; fRow++) {
                for (int fCol = 0; fCol < 7; fCol++) {
                    Pvalue += d_F_const[fRow * 7 + fCol] * N_s[tileRow + fRow][tileCol + fCol];
                }
            }
            P[row * width + col] = Pvalue;
        }
    }
}

__global__ void convolution_cached_tiled_2D_const_mem_kernel(const float *N,
                                                             float *P,
                                                             int width, int height) {
    int col = blockIdx.x * TILE_DIM + threadIdx.x;
    int row = blockIdx.y * TILE_DIM + threadIdx.y;

    // 1. 只加载 32x32 的主体进 Shared Memory，完全不管 Halo 边框
    __shared__ float N_s[TILE_DIM][TILE_DIM];
    if (row < height && col < width) {
        N_s[threadIdx.y][threadIdx.x] = N[row * width + col];
    } else {
        N_s[threadIdx.y][threadIdx.x] = 0.0f;
    }

    __syncthreads();

    // 2. 原汁原味的图 7.15 计算逻辑：
    // 在 Shared Memory 范围内的就读 N_s，超出 32x32 边界的 Halo 全部通过 else 分支硬读全局内存 N
    if (col < width && row < height) {
        float Pvalue = 0.0f;
        for (int fRow = 0; fRow < 2 * FILTER_RADIUS + 1; fRow++) {
            for (int fCol = 0; fCol < 2 * FILTER_RADIUS + 1; fCol++) {
                // 适配你测试集里一维的 d_F_const[49]
                float fVal = d_F_const[fRow * (2 * FILTER_RADIUS + 1) + fCol];

                if (threadIdx.x + fCol >= FILTER_RADIUS &&
                    threadIdx.x - FILTER_RADIUS + fCol < TILE_DIM &&
                    threadIdx.y + fRow >= FILTER_RADIUS &&
                    threadIdx.y - FILTER_RADIUS + fRow < TILE_DIM) {
                    
                    Pvalue += fVal * N_s[threadIdx.y - FILTER_RADIUS + fRow][threadIdx.x - FILTER_RADIUS + fCol];
                } else {
                    if (row + fRow >= FILTER_RADIUS &&
                        row - FILTER_RADIUS + fRow < height &&
                        col + fCol >= FILTER_RADIUS &&
                        col - FILTER_RADIUS + fCol < width) {
                        
                        Pvalue += fVal * N[(row - FILTER_RADIUS + fRow) * width + (col - FILTER_RADIUS + fCol)];
                    }
                }
            }
        }
        P[row * width + col] = Pvalue;
    }
}

// 内层函数：单次完整生命周期（只处理输入图像 N 和输出图像 P）
TestResult runConvolutionIteration(int width, int height)
{
    size_t img_bytes = width * height * sizeof(float);

    // 1. Host 输入与输出内存分配
    std::vector<float> h_N(width * height, 1.0f);
    std::vector<float> h_P(width * height, 0.0f);

    // 2. Device 图像显存分配（动态分配，消除 Cache 影响）
    float *d_N, *d_P;
    cudaMalloc(&d_N, img_bytes);
    cudaMalloc(&d_P, img_bytes);

    // 3. 将输入图像数据拷贝到全局显存（滤波器在 main 中已经初始化到常量内存了，此处无需重复拷贝）
    cudaMemcpy(d_N, h_N.data(), img_bytes, cudaMemcpyHostToDevice);

    // 4. 配置 Kernel 启动参数
    #if (PMPP == 0)
    #if (BLOCKSIZE_ISMAX == 0)
    dim3 blockDim(16, 16);  // 锁死 16*16
    dim3 gridDim((width + blockDim.x - 1) / blockDim.x,
                 (height + blockDim.y - 1) / blockDim.y);
    #elif (BLOCKSIZE_ISMAX == 1)
    dim3 blockDim(32, 32);  // 锁死 32*32
    dim3 gridDim((width + blockDim.x - 1) / blockDim.x,
                 (height + blockDim.y - 1) / blockDim.y);
    #endif
    #else
    #if (BLOCKSIZE_ISMAX == 0)
    // 测试 PMPP 16x16
    dim3 blockDim_16(16, 16);
    dim3 gridDim_16((width + PMPP_16_OUT_DIM - 1) / PMPP_16_OUT_DIM, 
                   (height + PMPP_16_OUT_DIM - 1) / PMPP_16_OUT_DIM);
    
    #else
    dim3 blockDim_32(32, 32);
    dim3 gridDim_32((width + PMPP_32_OUT_DIM - 1) / PMPP_32_OUT_DIM, 
                  (height + PMPP_32_OUT_DIM - 1) / PMPP_32_OUT_DIM);
    #endif
    #endif

    // 5. 仅对 Kernel 启动计时
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    #if (TEST_LEVEL == 0)   // 基础版本
    convolution_2D_basic_kernel<<<gridDim, blockDim>>>(d_N, d_P, width, height);
    #elif (TEST_LEVEL == 1) // MY 16x16
    convolution_2D_shared_kernel<<<gridDim, blockDim>>>(d_N, d_P, width, height);
    #elif (TEST_LEVEL == 2) // PMPP 16x16
    convolution_pmpp_16x16_kernel<<<gridDim_16, blockDim_16>>>(d_N, d_P, width, height);
    #elif (TEST_LEVEL == 3) // PMPP 32x32
    convolution_pmpp_32x32_kernel<<<gridDim_32, blockDim_32>>>(d_N, d_P, width, height);
    #elif (TEST_LEVEL == 4) // MY 32x32
    convolution_32x32_shared_kernel<<<gridDim, blockDim>>>(d_N, d_P, width, height);
    #elif (TEST_LEVEL == 5) // PMPP 32*32 Cache
    convolution_cached_tiled_2D_const_mem_kernel<<<gridDim, blockDim>>>(d_N, d_P, width, height);
    #endif
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float kernel_ms = 0;
    cudaEventElapsedTime(&kernel_ms, start, stop);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    // 6. 拷贝回 Host 用于结果校验
    cudaMemcpy(h_P.data(), d_P, img_bytes, cudaMemcpyDeviceToHost);

    // 7. 校验结果
    bool success = true;
    int mid_idx = (height / 2) * width + (width / 2);
    if (std::isnan(h_P[mid_idx]))
    {
        success = false;
    }

    // 8. 计算有效带宽
    double total_bytes = (double)width * height * 50.0 * sizeof(float);
    double bandwidth = (total_bytes / (kernel_ms * 1e-3)) / 1e9; // GB/s

    // 9. 释放 Device 资源
    cudaFree(d_N);
    cudaFree(d_P);

    return {kernel_ms, success, bandwidth};
}

// 外层函数：循环调用内层函数，多次迭代求平均值
void testConvolution(int width, int height, int iterations)
{
    std::cout << "========================================\n";
    std::cout << "图像尺寸: width = " << width << ", height = " << height << "\n";
    std::cout << "外层循环次数 (去除Cache影响): " << iterations << "\n";

    float total_kernel_ms = 0.0f;
    double total_bandwidth = 0.0;
    bool all_success = true;

    for (int i = 0; i < iterations; i++)
    {
        TestResult res = runConvolutionIteration(width, height);
        total_kernel_ms += res.kernel_ms;
        total_bandwidth += res.bandwidth;
        if (!res.success)
        {
            all_success = false;
        }
    }

    float avg_kernel_ms = total_kernel_ms / iterations;
    double avg_bandwidth = total_bandwidth / iterations;

    std::cout << "结果校验: " << (all_success ? "成功 (PASS)" : "失败 (FAIL)") << "\n";
    std::cout << "平均 Kernel 耗时: " << avg_kernel_ms << " ms\n";
    std::cout << "平均有效带宽: " << avg_bandwidth << " GB/s\n";
    std::cout << "========================================\n";
}

int main()
{
    // 在 main 函数中初始化滤波器并拷入常量内存
    std::vector<float> h_F(7 * 7, 1.0f / 49.0f);
    cudaMemcpyToSymbol(d_F_const, h_F.data(), 7 * 7 * sizeof(float));

    // 执行测试
    testConvolution(1024, 1024, 500);
    testConvolution(2048, 2048, 100);
    testConvolution(4096, 4096, 50);
    testConvolution(8192, 8192, 10);
    return 0;
}