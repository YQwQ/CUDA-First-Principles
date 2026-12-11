%%writefile reduce_1d_bench_v2.cu
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <iomanip>
#include <limits>

#ifndef LOOP_COUNT
#define LOOP_COUNT 3
#endif

constexpr int WARP_SIZE = 32;
constexpr int NUM_WARPS = 8;
constexpr int BLOCK_THREADS = WARP_SIZE * NUM_WARPS;          // 256
constexpr int CHUNK_ELEMS = BLOCK_THREADS * 4;               // 256 * float4 = 1024 floats
constexpr int STEPS_PER_BLOCK = 2 * LOOP_COUNT + 2;          // LOOP_COUNT=3 -> 8 chunks
constexpr int ELEMS_PER_BLOCK = CHUNK_ELEMS * STEPS_PER_BLOCK; // 8192 floats / block

#define CUDA_CHECK(call) do {                                                \
    cudaError_t err = (call);                                                \
    if (err != cudaSuccess) {                                                \
        std::cerr << "CUDA Error: " << cudaGetErrorString(err)               \
                  << " at " << __FILE__ << ":" << __LINE__ << "\n";        \
        std::exit(EXIT_FAILURE);                                             \
    }                                                                        \
} while (0)

__device__ __forceinline__ float sum_float4(float4 v) {
    return (v.x + v.y) + (v.z + v.w);
}

__device__ __forceinline__ float4 load_1f4(const float* __restrict__ ptr,
                                           size_t chunk_idx,
                                           int tid,
                                           size_t n) {
    size_t offset = chunk_idx * CHUNK_ELEMS + static_cast<size_t>(tid) * 4;
    float4 out = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    if (offset + 3 < n &&
        (reinterpret_cast<uintptr_t>(ptr + offset) % sizeof(float4) == 0)) {
        out = *reinterpret_cast<const float4*>(ptr + offset);
    } else {
        if (offset + 0 < n) out.x = ptr[offset + 0];
        if (offset + 1 < n) out.y = ptr[offset + 1];
        if (offset + 2 < n) out.z = ptr[offset + 2];
        if (offset + 3 < n) out.w = ptr[offset + 3];
    }
    return out;
}

__global__ void reduce_1d_f4_pingpong(const float* __restrict__ g_in,
                                     float* __restrict__ g_out,
                                     size_t n) {
    const int lane_id = threadIdx.x; // 0..31
    const int warp_id = threadIdx.y; // 0..7
    const int tid = warp_id * WARP_SIZE + lane_id;

    const size_t base_chunk = static_cast<size_t>(blockIdx.x) * STEPS_PER_BLOCK;

    float acc = 0.0f;
    float4 r_a;
    float4 r_b;

    int step = 0;

    // 1. 循环外起手：搬第 0 块到 r_a
    r_a = load_1f4(g_in, base_chunk + step, tid, n);
    ++step;

    // 2. 循环内：2 * LOOP_COUNT 块乒乓交替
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

    // 4. Warp 内 5 步洗牌（16, 8, 4, 2, 1）
    unsigned int mask = 0xffffffffu;
    acc += __shfl_down_sync(mask, acc, 16);
    acc += __shfl_down_sync(mask, acc, 8);
    acc += __shfl_down_sync(mask, acc, 4);
    acc += __shfl_down_sync(mask, acc, 2);
    acc += __shfl_down_sync(mask, acc, 1);

    // 5. 8 个 warp 汇集到 warp 0 再做 3 步洗牌（4, 2, 1）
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

double getPeakMemoryBandwidthGBs() {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    // prop.memoryClockRate 单位为 kHz，busWidth 单位为 bit -> 字节/秒 = kHz*1000 * (busWidth/8) * 2 (DDR)
    double bw_bytes_per_sec = static_cast<double>(prop.memoryClockRate) * 1000.0 *
                              (static_cast<double>(prop.memoryBusWidth) / 8.0) * 2.0;
    return bw_bytes_per_sec / 1e9;
}

struct BenchResult {
    float custom_avg_ms;
    float custom_min_ms;
    float cub_avg_ms;
    float cub_min_ms;
    float custom_result;
    float cub_result;
    double fp64_ref;
    int stages;
    bool passed;
};

BenchResult runBenchmark(size_t N, int warmup = 10, int iters = 50) {
    std::vector<float> h_in(N);
    double fp64_ref = 0.0;
    for (size_t i = 0; i < N; ++i) {
        float v = 0.01f * static_cast<float>((i % 7) + 1);
        h_in[i] = v;
        fp64_ref += static_cast<double>(v);
    }

    size_t in_bytes = N * sizeof(float);
    size_t max_mid_elems = std::max<size_t>(1, (N + ELEMS_PER_BLOCK - 1) / ELEMS_PER_BLOCK);

    float* d_in = nullptr;
    float* d_buf_a = nullptr;
    float* d_buf_b = nullptr;
    float* d_final = nullptr;
    float* d_cub_out = nullptr;

    CUDA_CHECK(cudaMalloc(&d_in, in_bytes));
    CUDA_CHECK(cudaMalloc(&d_buf_a, max_mid_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_buf_b, max_mid_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_final, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cub_out, sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), in_bytes, cudaMemcpyHostToDevice));

    void* d_temp = nullptr;
    size_t temp_bytes = 0;
    CUDA_CHECK(cub::DeviceReduce::Sum(d_temp, temp_bytes, d_in, d_cub_out, static_cast<int>(N)));
    CUDA_CHECK(cudaMalloc(&d_temp, temp_bytes));

    dim3 blockDim(WARP_SIZE, NUM_WARPS); // (32, 8)

    auto run_custom_once = [&](int& out_stages) {
        const float* d_src = d_in;
        size_t cur_n = N;
        int ping_pong = 0;
        out_stages = 0;

        while (cur_n > 1) {
            size_t next_n = (cur_n + ELEMS_PER_BLOCK - 1) / ELEMS_PER_BLOCK;
            float* d_dst = (next_n == 1) ? d_final : ((ping_pong == 0) ? d_buf_a : d_buf_b);
            reduce_1d_f4_pingpong<<<static_cast<unsigned int>(next_n), blockDim>>>(d_src, d_dst, cur_n);

            d_src = d_dst;
            cur_n = next_n;
            ping_pong ^= 1;
            ++out_stages;
        }
    };

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // ---- 阶段 1：Custom 独立预热 + 独立计时 ----
    int stages = 0;
    for (int w = 0; w < warmup; ++w) {
        run_custom_once(stages);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    float custom_total_ms = 0.0f;
    float custom_min_ms = std::numeric_limits<float>::infinity();
    for (int it = 0; it < iters; ++it) {
        CUDA_CHECK(cudaEventRecord(start));
        run_custom_once(stages);
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float dt = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&dt, start, stop));
        custom_total_ms += dt;
        custom_min_ms = std::min(custom_min_ms, dt);
    }

    // ---- 阶段 2：CUB 独立预热 + 独立计时 ----
    for (int w = 0; w < warmup; ++w) {
        CUDA_CHECK(cub::DeviceReduce::Sum(d_temp, temp_bytes, d_in, d_cub_out, static_cast<int>(N)));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    float cub_total_ms = 0.0f;
    float cub_min_ms = std::numeric_limits<float>::infinity();
    for (int it = 0; it < iters; ++it) {
        CUDA_CHECK(cudaEventRecord(start));
        CUDA_CHECK(cub::DeviceReduce::Sum(d_temp, temp_bytes, d_in, d_cub_out, static_cast<int>(N)));
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float dt = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&dt, start, stop));
        cub_total_ms += dt;
        cub_min_ms = std::min(cub_min_ms, dt);
    }

    float h_custom = 0.0f;
    float h_cub = 0.0f;
    CUDA_CHECK(cudaMemcpy(&h_custom, d_final, sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_cub, d_cub_out, sizeof(float), cudaMemcpyDeviceToHost));

    double rel_err_fp64 = std::abs(static_cast<double>(h_custom) - fp64_ref) /
                          std::max(1.0, std::abs(fp64_ref));
    bool passed = (rel_err_fp64 < 1e-4);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_temp));
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_buf_a));
    CUDA_CHECK(cudaFree(d_buf_b));
    CUDA_CHECK(cudaFree(d_final));
    CUDA_CHECK(cudaFree(d_cub_out));

    return {
        custom_total_ms / iters,
        custom_min_ms,
        cub_total_ms / iters,
        cub_min_ms,
        h_custom,
        h_cub,
        fp64_ref,
        stages,
        passed
    };
}

int main() {
    double peak_bw = getPeakMemoryBandwidthGBs();

    std::vector<size_t> test_sizes = {
        7ULL,                        // 单 block 内不足 1 个 float4 的极小尾数
        8192ULL,                     // 刚好 1 个 block
        8193ULL,                     // 刚好跨过 1 个 block（第 2 轮走边界兜底）
        1024ULL * 1024,              // 1M
        16ULL * 1024 * 1024,         // 16M
        40000ULL * 1024,             // ~40.96M
        50000ULL * 1024,             // ~51.20M
        65536ULL * 1024,             // 67.11M
        65536ULL * 1024 + 123,       // 非对齐尾数
        128ULL * 1024 * 1024         // 128M 大规模
    };

    std::cout << std::fixed;
    std::cout << "Config: blockDim=(32, 8), LOOP_COUNT=" << LOOP_COUNT
              << ", ELEMS_PER_BLOCK=" << ELEMS_PER_BLOCK
              << ", Peak Mem BW=" << std::setprecision(1) << peak_bw << " GB/s\n\n";

    for (size_t n : test_sizes) {
        BenchResult res = runBenchmark(n);
        double gb = (static_cast<double>(n) * sizeof(float)) / 1e9;
        double custom_avg_bw = gb / (res.custom_avg_ms / 1e3);
        double cub_avg_bw = gb / (res.cub_avg_ms / 1e3);
        double bw_util = (peak_bw > 0.0) ? (custom_avg_bw / peak_bw * 100.0) : 0.0;
        double speedup_vs_cub = (res.cub_avg_ms / res.custom_avg_ms) * 100.0;

        std::cout << "N=" << std::setw(10) << n
                  << " | Stg:" << res.stages
                  << " | Custom avg/min: " << std::setprecision(4) << res.custom_avg_ms << "/" << res.custom_min_ms << " ms"
                  << " (" << std::setprecision(1) << custom_avg_bw << " GB/s, " << bw_util << "% peak)"
                  << " | CUB avg: " << std::setprecision(4) << res.cub_avg_ms << " ms"
                  << " (" << std::setprecision(1) << cub_avg_bw << " GB/s)"
                  << " | vsCUB: " << std::setprecision(1) << speedup_vs_cub << "%"
                  << " | " << (res.passed ? "PASS" : "FAIL")
                  << " (custom=" << std::setprecision(2) << res.custom_result
                  << ", cub=" << res.cub_result
                  << ", fp64=" << res.fp64_ref << ")\n";
    }

    return 0;
}