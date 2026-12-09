%%writefile reduction_2d.cu
#include <cuda_runtime.h>
#include <cuda/atomic>
#include <iostream>
#include <vector>

#define BLOCK_ROW 8     // 8 warps = 256 线程, 降低单块线程数与同步代价
#define BLOCK_COL 32    // 保持 32 列合并访存最大化
#define ROWS_PER_BLOCK 256
#define CHUNK_ROWS 64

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