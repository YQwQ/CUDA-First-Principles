%%writefile bench_pingpong.cu
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>

#define BLOCK_ROW 8     // 8 warps = 256 线程
#define BLOCK_COL 32    // 保持 32 列合并访存最大化
#define ROWS_PER_BLOCK 256

#define CUDA_CHECK(call) do {                                                \
    cudaError_t err = (call);                                                \
    if (err != cudaSuccess) {                                                \
        std::cerr << "CUDA Error: " << cudaGetErrorString(err)               \
                  << " at " << __FILE__ << ":" << __LINE__ << "\n";        \
        std::exit(EXIT_FAILURE);                                             \
    }                                                                        \
} while (0)

__global__ void col_reduce_2d_32x8_pingpong(const float* __restrict__ g_data,
                                           float* __restrict__ g_out,
                                           int rows,
                                           int cols) {
    // blockDim = (32, 8): 256 线程
    // 两个 64x33 的 shared 数组做双缓冲, 每块仍覆盖 256 行 (4 * 64)
    __shared__ float smem0[64][33];
    __shared__ float smem1[64][33];
    __shared__ float temp[32];

    int warp_id = threadIdx.y;     // 0..7
    int lane_id = threadIdx.x;     // 0..31
    int col = blockIdx.x * BLOCK_COL + lane_id;
    int base_row = warp_id * 8;    // 每个 warp 在 64 行分片里搬 8 行 (8 * 8 = 64)
    int block_base_row = blockIdx.y * ROWS_PER_BLOCK;

    int smem_row;
    int g_row;
    float val;

    // 256 个线程分成 32 组, 每组 8 个连续线程负责同一列的 64 行
    int tid = warp_id * 32 + lane_id;      // 0..255
    int target_col = tid >> 3;             // tid / 8 -> 0..31 (覆盖全部 32 列)
    int group_lane = tid & 7;              // tid % 8 -> 0..7  (组内第几个线程)
    int row_start = group_lane * 8;        // 0, 8, 16, ..., 56 (最高 56+7=63, 不越界)

    float acc = 0.0f;
    float r0, r1, r2, r3, r4, r5, r6, r7;
    unsigned int mask = 0xffffffffu;

    // ==================== 阶段 0: 搬运第 1 批 (0..63 行) -> smem0 ====================
    smem_row = base_row + 0;
    g_row = block_base_row + 0 + smem_row;
    val = 0.0f;
    if (g_row < rows && col < cols) val = g_data[g_row * cols + col];
    smem0[smem_row][lane_id] = val;

    smem_row = base_row + 1;
    g_row = block_base_row + 0 + smem_row;
    val = 0.0f;
    if (g_row < rows && col < cols) val = g_data[g_row * cols + col];
    smem0[smem_row][lane_id] = val;

    smem_row = base_row + 2;
    g_row = block_base_row + 0 + smem_row;
    val = 0.0f;
    if (g_row < rows && col < cols) val = g_data[g_row * cols + col];
    smem0[smem_row][lane_id] = val;

    smem_row = base_row + 3;
    g_row = block_base_row + 0 + smem_row;
    val = 0.0f;
    if (g_row < rows && col < cols) val = g_data[g_row * cols + col];
    smem0[smem_row][lane_id] = val;

    smem_row = base_row + 4;
    g_row = block_base_row + 0 + smem_row;
    val = 0.0f;
    if (g_row < rows && col < cols) val = g_data[g_row * cols + col];
    smem0[smem_row][lane_id] = val;

    smem_row = base_row + 5;
    g_row = block_base_row + 0 + smem_row;
    val = 0.0f;
    if (g_row < rows && col < cols) val = g_data[g_row * cols + col];
    smem0[smem_row][lane_id] = val;

    smem_row = base_row + 6;
    g_row = block_base_row + 0 + smem_row;
    val = 0.0f;
    if (g_row < rows && col < cols) val = g_data[g_row * cols + col];
    smem0[smem_row][lane_id] = val;

    smem_row = base_row + 7;
    g_row = block_base_row + 0 + smem_row;
    val = 0.0f;
    if (g_row < rows && col < cols) val = g_data[g_row * cols + col];
    smem0[smem_row][lane_id] = val;

    __syncthreads();

    // ==================== 阶段 1: 搬第 2 批 (64..127 行) -> smem1, 同时算 smem0 ====================
    smem_row = base_row + 0;
    g_row = block_base_row + 64 + smem_row;
    val = 0.0f;
    if (g_row < rows && col < cols) val = g_data[g_row * cols + col];
    smem1[smem_row][lane_id] = val;

    smem_row = base_row + 1;
    g_row = block_base_row + 64 + smem_row;
    val = 0.0f;
    if (g_row < rows && col < cols) val = g_data[g_row * cols + col];
    smem1[smem_row][lane_id] = val;

    smem_row = base_row + 2;
    g_row = block_base_row + 64 + smem_row;
    val = 0.0f;
    if (g_row < rows && col < cols) val = g_data[g_row * cols + col];
    smem1[smem_row][lane_id] = val;

    smem_row = base_row + 3;
    g_row = block_base_row + 64 + smem_row;
    val = 0.0f;
    if (g_row < rows && col < cols) val = g_data[g_row * cols + col];
    smem1[smem_row][lane_id] = val;

    smem_row = base_row + 4;
    g_row = block_base_row + 64 + smem_row;
    val = 0.0f;
    if (g_row < rows && col < cols) val = g_data[g_row * cols + col];
    smem1[smem_row][lane_id] = val;

    smem_row = base_row + 5;
    g_row = block_base_row + 64 + smem_row;
    val = 0.0f;
    if (g_row < rows && col < cols) val = g_data[g_row * cols + col];
    smem1[smem_row][lane_id] = val;

    smem_row = base_row + 6;
    g_row = block_base_row + 64 + smem_row;
    val = 0.0f;
    if (g_row < rows && col < cols) val = g_data[g_row * cols + col];
    smem1[smem_row][lane_id] = val;

    smem_row = base_row + 7;
    g_row = block_base_row + 64 + smem_row;
    val = 0.0f;
    if (g_row < rows && col < cols) val = g_data[g_row * cols + col];
    smem1[smem_row][lane_id] = val;

    r0 = smem0[row_start + 0][target_col];
    r1 = smem0[row_start + 1][target_col];
    r2 = smem0[row_start + 2][target_col];
    r3 = smem0[row_start + 3][target_col];
    r4 = smem0[row_start + 4][target_col];
    r5 = smem0[row_start + 5][target_col];
    r6 = smem0[row_start + 6][target_col];
    r7 = smem0[row_start + 7][target_col];

    r0 += r1;
    r2 += r3;
    r4 += r5;
    r6 += r7;
    r0 += r2;
    r4 += r6;
    r0 += r4;
    acc += r0;

    __syncthreads();

    // ==================== 阶段 2: 搬第 3 批 (128..191 行) -> smem0, 同时算 smem1 ====================
    smem_row = base_row + 0;
    g_row = block_base_row + 128 + smem_row;
    val = 0.0f;
    if (g_row < rows && col < cols) val = g_data[g_row * cols + col];
    smem0[smem_row][lane_id] = val;

    smem_row = base_row + 1;
    g_row = block_base_row + 128 + smem_row;
    val = 0.0f;
    if (g_row < rows && col < cols) val = g_data[g_row * cols + col];
    smem0[smem_row][lane_id] = val;

    smem_row = base_row + 2;
    g_row = block_base_row + 128 + smem_row;
    val = 0.0f;
    if (g_row < rows && col < cols) val = g_data[g_row * cols + col];
    smem0[smem_row][lane_id] = val;

    smem_row = base_row + 3;
    g_row = block_base_row + 128 + smem_row;
    val = 0.0f;
    if (g_row < rows && col < cols) val = g_data[g_row * cols + col];
    smem0[smem_row][lane_id] = val;

    smem_row = base_row + 4;
    g_row = block_base_row + 128 + smem_row;
    val = 0.0f;
    if (g_row < rows && col < cols) val = g_data[g_row * cols + col];
    smem0[smem_row][lane_id] = val;

    smem_row = base_row + 5;
    g_row = block_base_row + 128 + smem_row;
    val = 0.0f;
    if (g_row < rows && col < cols) val = g_data[g_row * cols + col];
    smem0[smem_row][lane_id] = val;

    smem_row = base_row + 6;
    g_row = block_base_row + 128 + smem_row;
    val = 0.0f;
    if (g_row < rows && col < cols) val = g_data[g_row * cols + col];
    smem0[smem_row][lane_id] = val;

    smem_row = base_row + 7;
    g_row = block_base_row + 128 + smem_row;
    val = 0.0f;
    if (g_row < rows && col < cols) val = g_data[g_row * cols + col];
    smem0[smem_row][lane_id] = val;

    r0 = smem1[row_start + 0][target_col];
    r1 = smem1[row_start + 1][target_col];
    r2 = smem1[row_start + 2][target_col];
    r3 = smem1[row_start + 3][target_col];
    r4 = smem1[row_start + 4][target_col];
    r5 = smem1[row_start + 5][target_col];
    r6 = smem1[row_start + 6][target_col];
    r7 = smem1[row_start + 7][target_col];

    r0 += r1;
    r2 += r3;
    r4 += r5;
    r6 += r7;
    r0 += r2;
    r4 += r6;
    r0 += r4;
    acc += r0;

    __syncthreads();

    // ==================== 阶段 3: 搬第 4 批 (192..255 行) -> smem1, 同时算 smem0 ====================
    smem_row = base_row + 0;
    g_row = block_base_row + 192 + smem_row;
    val = 0.0f;
    if (g_row < rows && col < cols) val = g_data[g_row * cols + col];
    smem1[smem_row][lane_id] = val;

    smem_row = base_row + 1;
    g_row = block_base_row + 192 + smem_row;
    val = 0.0f;
    if (g_row < rows && col < cols) val = g_data[g_row * cols + col];
    smem1[smem_row][lane_id] = val;

    smem_row = base_row + 2;
    g_row = block_base_row + 192 + smem_row;
    val = 0.0f;
    if (g_row < rows && col < cols) val = g_data[g_row * cols + col];
    smem1[smem_row][lane_id] = val;

    smem_row = base_row + 3;
    g_row = block_base_row + 192 + smem_row;
    val = 0.0f;
    if (g_row < rows && col < cols) val = g_data[g_row * cols + col];
    smem1[smem_row][lane_id] = val;

    smem_row = base_row + 4;
    g_row = block_base_row + 192 + smem_row;
    val = 0.0f;
    if (g_row < rows && col < cols) val = g_data[g_row * cols + col];
    smem1[smem_row][lane_id] = val;

    smem_row = base_row + 5;
    g_row = block_base_row + 192 + smem_row;
    val = 0.0f;
    if (g_row < rows && col < cols) val = g_data[g_row * cols + col];
    smem1[smem_row][lane_id] = val;

    smem_row = base_row + 6;
    g_row = block_base_row + 192 + smem_row;
    val = 0.0f;
    if (g_row < rows && col < cols) val = g_data[g_row * cols + col];
    smem1[smem_row][lane_id] = val;

    smem_row = base_row + 7;
    g_row = block_base_row + 192 + smem_row;
    val = 0.0f;
    if (g_row < rows && col < cols) val = g_data[g_row * cols + col];
    smem1[smem_row][lane_id] = val;

    r0 = smem0[row_start + 0][target_col];
    r1 = smem0[row_start + 1][target_col];
    r2 = smem0[row_start + 2][target_col];
    r3 = smem0[row_start + 3][target_col];
    r4 = smem0[row_start + 4][target_col];
    r5 = smem0[row_start + 5][target_col];
    r6 = smem0[row_start + 6][target_col];
    r7 = smem0[row_start + 7][target_col];

    r0 += r1;
    r2 += r3;
    r4 += r5;
    r6 += r7;
    r0 += r2;
    r4 += r6;
    r0 += r4;
    acc += r0;

    __syncthreads();

    // ==================== 阶段 4: 收尾算 smem1 ====================
    r0 = smem1[row_start + 0][target_col];
    r1 = smem1[row_start + 1][target_col];
    r2 = smem1[row_start + 2][target_col];
    r3 = smem1[row_start + 3][target_col];
    r4 = smem1[row_start + 4][target_col];
    r5 = smem1[row_start + 5][target_col];
    r6 = smem1[row_start + 6][target_col];
    r7 = smem1[row_start + 7][target_col];

    r0 += r1;
    r2 += r3;
    r4 += r5;
    r6 += r7;
    r0 += r2;
    r4 += r6;
    r0 += r4;
    acc += r0;

    // ==================== 组内 8 线程洗牌归约 (只需 1, 2, 4 三步) ====================
    acc += __shfl_down_sync(mask, acc, 1);
    acc += __shfl_down_sync(mask, acc, 2);
    acc += __shfl_down_sync(mask, acc, 4);

    if (group_lane == 0) {
        temp[target_col] = acc;
    }
    __syncthreads();

    // ==================== 合并写出全部 32 列 ====================
    if (warp_id == 0) {
        int out_col = blockIdx.x * BLOCK_COL + lane_id;
        if (out_col < cols) {
            g_out[blockIdx.y * cols + out_col] = temp[lane_id];
        }
    }
}

float benchmarkPingPongRows(int rows, int cols, int& num_stages, bool& passed) {
    size_t N = static_cast<size_t>(rows) * cols;
    std::vector<float> h_in(N);
    std::vector<double> h_ref(cols, 0.0);

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            float v = 0.01f * (((r + c) % 7) + 1);
            h_in[static_cast<size_t>(r) * cols + c] = v;
            h_ref[c] += static_cast<double>(v);
        }
    }

    size_t in_bytes = N * sizeof(float);
    size_t out_bytes = static_cast<size_t>(cols) * sizeof(float);
    int max_mid_rows = std::max(1, (rows + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK);

    float* d_in = nullptr;
    float* d_buf_a = nullptr;
    float* d_buf_b = nullptr;
    float* d_final = nullptr;

    CUDA_CHECK(cudaMalloc(&d_in, in_bytes));
    CUDA_CHECK(cudaMalloc(&d_buf_a, static_cast<size_t>(max_mid_rows) * cols * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_buf_b, static_cast<size_t>(max_mid_rows) * cols * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_final, out_bytes));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), in_bytes, cudaMemcpyHostToDevice));

    dim3 blockDim(BLOCK_COL, BLOCK_ROW); // (32, 8) = 256 线程
    int grid_x = (cols + BLOCK_COL - 1) / BLOCK_COL;

    const float* d_src = d_in;
    int cur_rows = rows;
    int ping_pong = 0;
    num_stages = 0;
    float total_ms = 0.0f;

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaDeviceSynchronize());

    while (cur_rows > 1) {
        int next_rows = (cur_rows + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
        float* d_dst = (next_rows == 1) ? d_final : ((ping_pong == 0) ? d_buf_a : d_buf_b);
        dim3 gridDim(grid_x, next_rows);

        CUDA_CHECK(cudaEventRecord(start));
        col_reduce_2d_32x8_pingpong<<<gridDim, blockDim>>>(d_src, d_dst, cur_rows, cols);
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float step_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&step_ms, start, stop));
        total_ms += step_ms;

        d_src = d_dst;
        cur_rows = next_rows;
        ping_pong ^= 1;
        ++num_stages;
    }

    std::vector<float> h_out(cols);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_final, out_bytes, cudaMemcpyDeviceToHost));

    passed = true;
    for (int c = 0; c < cols; ++c) {
        double diff = std::abs(static_cast<double>(h_out[c]) - h_ref[c]);
        if (diff > 5e-2) {
            passed = false;
            break;
        }
    }

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_buf_a));
    CUDA_CHECK(cudaFree(d_buf_b));
    CUDA_CHECK(cudaFree(d_final));

    return total_ms;
}

float benchmarkCubFlatScalar(int rows, int cols) {
    size_t N = static_cast<size_t>(rows) * cols;
    std::vector<float> h_in(N, 0.01f);

    float* d_in = nullptr;
    float* d_sum = nullptr;
    void* d_temp = nullptr;
    size_t temp_bytes = 0;

    CUDA_CHECK(cudaMalloc(&d_in, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sum, sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), N * sizeof(float), cudaMemcpyHostToDevice));

    CUDA_CHECK(cub::DeviceReduce::Sum(d_temp, temp_bytes, d_in, d_sum, static_cast<int>(N)));
    CUDA_CHECK(cudaMalloc(&d_temp, temp_bytes));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaEventRecord(start));
    CUDA_CHECK(cub::DeviceReduce::Sum(d_temp, temp_bytes, d_in, d_sum, static_cast<int>(N)));
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_temp));
    CUDA_CHECK(cudaFree(d_sum));
    CUDA_CHECK(cudaFree(d_in));

    return ms;
}

int main() {
    const int cols = 1024;
    std::vector<int> test_rows = {65536, 50000, 40000};

    float cub_scalar_ms = benchmarkCubFlatScalar(65536, cols);
    std::cout << "[Reference] CUB DeviceReduce::Sum (65536 x 1024 -> 1 scalar): "
              << cub_scalar_ms << " ms\n\n";

    for (int r : test_rows) {
        int stages = 0;
        bool passed = false;
        float ms = benchmarkPingPongRows(r, cols, stages, passed);
        std::cout << "Rows: " << r << " x " << cols
                  << " -> 1 x " << cols
                  << " | Stages: " << stages
                  << " | Time: " << ms << " ms"
                  << " | Check: " << (passed ? "PASS" : "FAIL") << "\n";
    }

    return 0;
}