%%writefile reduction_2d.cu
#include <cuda_runtime.h>
#include <cuda/atomic>
#include <iostream>
#include <vector>

// 数据参数
#define BLOCK_ROW 32    // 为了压缩倍率 (如果需要压缩的数据很少, 那么效果不会很好)
#define BLOCK_COL 32    // 为了合并

__global__ void col_reduce_2d_c8_shfl(const float* __restrict__ g_data,
                                      float* __restrict__ g_out,
                                      int rows,
                                      int cols) {
    // 二维线程块: blockDim = (32, 32)
    // threadIdx.x: 0..31 (warp 内线程号 / 合并列偏移)
    // threadIdx.y: 0..31 (warp_id)
    // 32 warps * 8 行/warp = 256 行, 每行 32 列 -> 32768 B (32 KB)
   __shared__ float smem[256][33];  // 规避 bank 冲突 
   __shared__ float temp[32];

    int warp_id = threadIdx.y;
    int lane_id = threadIdx.x;
    int col = blockIdx.x * BLOCK_COL + lane_id;
    int base_row = warp_id * 8;

    int smem_row;   // smem_row
    int g_row;      // global_row
    float val;

    //  ----------------------------------------    搬运    ---------------------------------------------
    smem_row = base_row + 0;
    g_row = blockIdx.y * 256 + smem_row;    // 起始行 + 偏移行
    val = 0.0f;
    if (g_row < rows && col < cols) val = g_data[g_row * cols + col];
    smem[smem_row][lane_id] = val;

    smem_row = base_row + 1;
    g_row = blockIdx.y * 256 + smem_row;
    val = 0.0f;
    if (g_row < rows && col < cols) val = g_data[g_row * cols + col];
    smem[smem_row][lane_id] = val;

    smem_row = base_row + 2;
    g_row = blockIdx.y * 256 + smem_row;
    val = 0.0f;
    if (g_row < rows && col < cols) val = g_data[g_row * cols + col];
    smem[smem_row][lane_id] = val;

    smem_row = base_row + 3;
    g_row = blockIdx.y * 256 + smem_row;
    val = 0.0f;
    if (g_row < rows && col < cols) val = g_data[g_row * cols + col];
    smem[smem_row][lane_id] = val;

    smem_row = base_row + 4;
    g_row = blockIdx.y * 256 + smem_row;
    val = 0.0f;
    if (g_row < rows && col < cols) val = g_data[g_row * cols + col];
    smem[smem_row][lane_id] = val;

    smem_row = base_row + 5;
    g_row = blockIdx.y * 256 + smem_row;
    val = 0.0f;
    if (g_row < rows && col < cols) val = g_data[g_row * cols + col];
    smem[smem_row][lane_id] = val;

    smem_row = base_row + 6;
    g_row = blockIdx.y * 256 + smem_row;
    val = 0.0f;
    if (g_row < rows && col < cols) val = g_data[g_row * cols + col];
    smem[smem_row][lane_id] = val;

    smem_row = base_row + 7;
    g_row = blockIdx.y * 256 + smem_row;
    val = 0.0f;
    if (g_row < rows && col < cols) val = g_data[g_row * cols + col];
    smem[smem_row][lane_id] = val;

    __syncthreads();  // 确保全局访存写入 smem 已全部完成
    //  ----------------------------------------    搬运结束    --------------------------------------------
    //  ----------------------------------------    寄存器运算  --------------------------------------------
    int target_col = warp_id;              // warp0 -> 第0列, warp1 -> 第1列, ..., warp31 -> 第31列
    int row_start = lane_id * 8;           // lane0 -> 0, lane1 -> 8, ..., lane31 -> 248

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
    //  ----------------------------------------    运算结束    --------------------------------------------
    //  ----------------------------------------    开始洗牌    --------------------------------------------
    unsigned int mask = 0xffffffffu;

    r0 += __shfl_down_sync(mask, r0, 1);
    r0 += __shfl_down_sync(mask, r0, 2);
    r0 += __shfl_down_sync(mask, r0, 4);
    r0 += __shfl_down_sync(mask, r0, 8);
    r0 += __shfl_down_sync(mask, r0, 16);
    //  ----------------------------------------    洗牌结束    --------------------------------------------
    //  ----------------------------------------    合并搬运    --------------------------------------------
    if(lane_id == 0)
        temp[warp_id] = r0;
    __syncthreads();
    if (warp_id == 0) {
        int out_col = blockIdx.x * BLOCK_COL + lane_id;
        if (out_col < cols) {
            g_out[blockIdx.y * cols + out_col] = temp[lane_id];
        }
    }
}
