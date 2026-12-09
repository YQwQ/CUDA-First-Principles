%%writefile reduce_2d_bench.cu
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>

#define BLOCK_ROW 32
#define BLOCK_COL 32
#define ROWS_PER_BLOCK 256

#define CUDA_CHECK(call) do {                                                \
    cudaError_t err = (call);                                                \
    if (err != cudaSuccess) {                                                \
        std::cerr << "CUDA Error: " << cudaGetErrorString(err)               \
                  << " at " << __FILE__ << ":" << __LINE__ << "\n";        \
        std::exit(EXIT_FAILURE);                                             \
    }                                                                        \
} while (0)

__global__ void col_reduce_2d_c8_shfl(const float* __restrict__ g_data,
                                      float* __restrict__ g_out,
                                      int valid_rows,
                                      int valid_cols,
                                      int out_rows) {
    __shared__ float smem[256][33];
    __shared__ float temp[32];

    int warp_id = threadIdx.y;
    int lane_id = threadIdx.x;
    int col = blockIdx.x * BLOCK_COL + lane_id;
    int base_row = warp_id * 8;

    int smem_row;
    int g_row;
    float val;

    // -------------------- 搬运 (8 轮完全展开) --------------------
    smem_row = base_row + 0;
    g_row = blockIdx.y * ROWS_PER_BLOCK + smem_row;
    val = 0.0f;
    if (g_row < valid_rows && col < valid_cols) val = g_data[g_row * valid_cols + col];
    smem[smem_row][lane_id] = val;

    smem_row = base_row + 1;
    g_row = blockIdx.y * ROWS_PER_BLOCK + smem_row;
    val = 0.0f;
    if (g_row < valid_rows && col < valid_cols) val = g_data[g_row * valid_cols + col];
    smem[smem_row][lane_id] = val;

    smem_row = base_row + 2;
    g_row = blockIdx.y * ROWS_PER_BLOCK + smem_row;
    val = 0.0f;
    if (g_row < valid_rows && col < valid_cols) val = g_data[g_row * valid_cols + col];
    smem[smem_row][lane_id] = val;

    smem_row = base_row + 3;
    g_row = blockIdx.y * ROWS_PER_BLOCK + smem_row;
    val = 0.0f;
    if (g_row < valid_rows && col < valid_cols) val = g_data[g_row * valid_cols + col];
    smem[smem_row][lane_id] = val;

    smem_row = base_row + 4;
    g_row = blockIdx.y * ROWS_PER_BLOCK + smem_row;
    val = 0.0f;
    if (g_row < valid_rows && col < valid_cols) val = g_data[g_row * valid_cols + col];
    smem[smem_row][lane_id] = val;

    smem_row = base_row + 5;
    g_row = blockIdx.y * ROWS_PER_BLOCK + smem_row;
    val = 0.0f;
    if (g_row < valid_rows && col < valid_cols) val = g_data[g_row * valid_cols + col];
    smem[smem_row][lane_id] = val;

    smem_row = base_row + 6;
    g_row = blockIdx.y * ROWS_PER_BLOCK + smem_row;
    val = 0.0f;
    if (g_row < valid_rows && col < valid_cols) val = g_data[g_row * valid_cols + col];
    smem[smem_row][lane_id] = val;

    smem_row = base_row + 7;
    g_row = blockIdx.y * ROWS_PER_BLOCK + smem_row;
    val = 0.0f;
    if (g_row < valid_rows && col < valid_cols) val = g_data[g_row * valid_cols + col];
    smem[smem_row][lane_id] = val;

    __syncthreads();

    // -------------------- 寄存器读取与树形归约 --------------------
    int target_col = warp_id;
    int row_start = lane_id * 8;

    float r0 = smem[row_start + 0][target_col];
    float r1 = smem[row_start + 1][target_col];
    float r2 = smem[row_start + 2][target_col];
    float r3 = smem[row_start + 3][target_col];
    float r4 = smem[row_start + 4][target_col];
    float r5 = smem[row_start + 5][target_col];
    float r6 = smem[row_start + 6][target_col];
    float r7 = smem[row_start + 7][target_col];

    r0 += r1;
    r2 += r3;
    r4 += r5;
    r6 += r7;
    r0 += r2;
    r4 += r6;
    r0 += r4;

    // -------------------- Warp 洗牌归约 --------------------
    unsigned int mask = 0xffffffffu;
    r0 += __shfl_down_sync(mask, r0, 1);
    r0 += __shfl_down_sync(mask, r0, 2);
    r0 += __shfl_down_sync(mask, r0, 4);
    r0 += __shfl_down_sync(mask, r0, 8);
    r0 += __shfl_down_sync(mask, r0, 16);

    // -------------------- 合并写回 --------------------
    if (lane_id == 0) {
        temp[warp_id] = r0;
    }
    __syncthreads();

    if (warp_id == 0) {
        int out_col = blockIdx.x * BLOCK_COL + lane_id;
        int out_row = blockIdx.y;
        if (out_row < out_rows && out_col < valid_cols) {
            g_out[out_row * valid_cols + out_col] = temp[lane_id];
        }
    }
}

// 自动多轮压平到 1 x cols（不依赖 cudaMemset）
float reduceToOneRow(const std::vector<float>& h_in,
                     const std::vector<double>& h_ref_1xcols,
                     int rows, int cols,
                     int& num_stages,
                     bool& passed) {
    size_t in_bytes = static_cast<size_t>(rows) * cols * sizeof(float);
    size_t out_bytes = static_cast<size_t>(cols) * sizeof(float);

    float* d_cur = nullptr;
    float* d_final = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cur, in_bytes));
    CUDA_CHECK(cudaMalloc(&d_final, out_bytes));
    CUDA_CHECK(cudaMemcpy(d_cur, h_in.data(), in_bytes, cudaMemcpyHostToDevice));

    dim3 blockDim(BLOCK_COL, BLOCK_ROW);
    int grid_x = (cols + BLOCK_COL - 1) / BLOCK_COL;

    int cur_rows = rows;
    num_stages = 0;
    float total_ms = 0.0f;

    // 预分配足够大的中间缓冲区（最多不超过 cur_rows / ROWS_PER_BLOCK + 1）
    int max_mid_rows = std::max(1, (rows + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK);
    float* d_buf_a = nullptr;
    float* d_buf_b = nullptr;
    CUDA_CHECK(cudaMalloc(&d_buf_a, static_cast<size_t>(max_mid_rows) * cols * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_buf_b, static_cast<size_t>(max_mid_rows) * cols * sizeof(float)));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaDeviceSynchronize());
    int ping_pong = 0;

    while (cur_rows > 1) {
        int next_rows = (cur_rows + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
        float* d_dst = (next_rows == 1) ? d_final : ((ping_pong == 0) ? d_buf_a : d_buf_b);
        dim3 gridDim(grid_x, next_rows);

        CUDA_CHECK(cudaEventRecord(start));
        col_reduce_2d_c8_shfl<<<gridDim, blockDim>>>(d_cur, d_dst, cur_rows, cols, next_rows);
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float step_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&step_ms, start, stop));
        total_ms += step_ms;

        d_cur = d_dst;
        cur_rows = next_rows;
        ping_pong ^= 1;
        ++num_stages;
    }

    std::vector<float> h_out(cols);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_final, out_bytes, cudaMemcpyDeviceToHost));

    passed = true;
    for (int c = 0; c < cols; ++c) {
        double diff = std::abs(static_cast<double>(h_out[c]) - h_ref_1xcols[c]);
        // 累加行数多时允许适度浮点累积误差
        if (diff > 5e-2) {
            passed = false;
            break;
        }
    }

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_buf_a));
    CUDA_CHECK(cudaFree(d_buf_b));
    CUDA_CHECK(cudaFree(d_final));
    // 注意：d_cur 若指向 d_in，则单独释放 d_in
    // 简化起见，若 num_stages == 0（rows == 1）需注意指针归属；此处 rows >= 40000 必有 num_stages >= 1
    // 重新用独立 d_in 指针管理更清晰：

    return total_ms;
}

// 独立管理 d_in 的清晰包装
float benchmarkCustomRows(int rows, int cols, int& num_stages, bool& passed) {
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

    dim3 blockDim(BLOCK_COL, BLOCK_ROW);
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
        col_reduce_2d_c8_shfl<<<gridDim, blockDim>>>(d_src, d_dst, cur_rows, cols, next_rows);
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

// 参照：65536 x 1024 整表一维压成 1 个标量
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
        float ms = benchmarkCustomRows(r, cols, stages, passed);
        std::cout << "Rows: " << r << " x " << cols
                  << " -> 1 x " << cols
                  << " | Stages: " << stages
                  << " | Time: " << ms << " ms"
                  << " | Check: " << (passed ? "PASS" : "FAIL") << "\n";
    }

    return 0;
}