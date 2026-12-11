#include <cuda_runtime.h>

#ifndef LOOP_COUNT
#define LOOP_COUNT 3
#endif

constexpr int WARP_SIZE = 32;
constexpr int NUM_WARPS = 8;
constexpr int BLOCK_THREADS = WARP_SIZE * NUM_WARPS; // 256
constexpr int CHUNK_ELEMS = BLOCK_THREADS * 4;       // 256 * float4 = 1024 floats

__device__ __forceinline__ float sum_float4(float4 v) {
    return (v.x + v.y) + (v.z + v.w);
}

// 搬运第 chunk_idx 个 1024-float 块中的 1 个 float4（tid 对应 0..255）
__device__ __forceinline__ float4 load_1f4(const float* __restrict__ ptr,
                                           size_t chunk_idx,
                                           int tid,
                                           int n) {
    size_t offset = chunk_idx * CHUNK_ELEMS + static_cast<size_t>(tid) * 4;
    float4 out = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    if (offset + 3 < static_cast<size_t>(n) &&
        (reinterpret_cast<uintptr_t>(ptr + offset) % sizeof(float4) == 0)) {
        out = *reinterpret_cast<const float4*>(ptr + offset);
    } else {
        if (offset + 0 < static_cast<size_t>(n)) out.x = ptr[offset + 0];
        if (offset + 1 < static_cast<size_t>(n)) out.y = ptr[offset + 1];
        if (offset + 2 < static_cast<size_t>(n)) out.z = ptr[offset + 2];
        if (offset + 3 < static_cast<size_t>(n)) out.w = ptr[offset + 3];
    }
    return out;
}

__global__ void reduce_1d_f4_pingpong(const float* __restrict__ g_in,
                                     float* __restrict__ g_out,
                                     int n) {
    const int lane_id = threadIdx.x; // 0..31
    const int warp_id = threadIdx.y; // 0..7
    const int tid = warp_id * WARP_SIZE + lane_id;

    // 每个 block 负责的总步数：序幕 1 块 + 循环 (2 * LOOP_COUNT) 块 + 收尾 1 块
    constexpr int STEPS_PER_BLOCK = 2 * LOOP_COUNT + 2;
    const size_t base_chunk = static_cast<size_t>(blockIdx.x) * STEPS_PER_BLOCK;

    float acc = 0.0f;
    float4 r_a;
    float4 r_b;

    int step = 0;

    // 1. 循环外起手：搬第 0 个 1024 块到 r_a
    r_a = load_1f4(g_in, base_chunk + step, tid, n);
    ++step;

    // 2. 循环内：每次迭代做两拍（搬下一块到 r_b 同时算 r_a；搬再下一块到 r_a 同时算 r_b）
    #pragma unroll 1
    for (int i = 0; i < LOOP_COUNT; ++i) {
        r_b = load_1f4(g_in, base_chunk + step, tid, n);
        ++step;
        acc += sum_float4(r_a);

        r_a = load_1f4(g_in, base_chunk + step, tid, n);
        ++step;
        acc += sum_float4(r_b);
    }

    // 3. 循环外收尾：搬最后一块到 r_b -> 算 r_a -> 算 r_b
    r_b = load_1f4(g_in, base_chunk + step, tid, n);
    acc += sum_float4(r_a);
    acc += sum_float4(r_b);

    // 4. Warp 内 5 步洗牌（16, 8, 4, 2, 1），结果聚到各 warp 的 lane 0
    unsigned int mask = 0xffffffffu;
    acc += __shfl_down_sync(mask, acc, 16);
    acc += __shfl_down_sync(mask, acc, 8);
    acc += __shfl_down_sync(mask, acc, 4);
    acc += __shfl_down_sync(mask, acc, 2);
    acc += __shfl_down_sync(mask, acc, 1);

    // 5. 8 个 warp 的 lane 0 汇集到 warp 0，再做 3 步洗牌（4, 2, 1）输出 1 个值
    __shared__ float warp_sums[NUM_WARPS];
    if (lane_id == 0) {
        warp_sums[warp_id] = acc;
    }
    __syncthreads();

    if (warp_id == 0) {
        float block_sum = (lane_id < NUM_WARPS) ? warp_sums[lane_id] : 0.0f;
        block_sum += __shfl_down_sync(mask, block_sum, 4);
        block_sum += __shfl_down_sync(mask, block_sum, 2);
        block_sum += __shfl_down_sync(mask, block_sum, 1);

        if (lane_id == 0) {
            g_out[blockIdx.x] = block_sum;
        }
    }
}