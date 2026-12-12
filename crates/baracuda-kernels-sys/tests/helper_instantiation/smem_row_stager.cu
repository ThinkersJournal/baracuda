// SPDX-FileCopyrightText: 2026 Eric Evans
// SPDX-License-Identifier: MIT OR Apache-2.0
// Template instantiation of baracuda_smem_row_stager.cuh (SA-29). Compiled by
// tools/check-helper-instantiation.py; no kernel here is ever launched.
#include <cstdint>
#include "baracuda_smem_row_stager.cuh"

#include <cstdio>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

template <typename S, typename G>
__global__ void stage(const G* x, G* y, int64_t n, int64_t stride) {
    extern __shared__ __align__(8) unsigned char raw[];
    S* smem = reinterpret_cast<S*>(raw);
    baracuda::smem_stage_row(smem, x, n);
    baracuda::smem_unstage_row(y, smem, n);
    __syncthreads();
    baracuda::smem_stage_row_strided(smem, x, n, stride);
    baracuda::smem_unstage_row_strided(y, smem, n, stride);
}
template __global__ void stage<float, float>(const float*, float*, int64_t, int64_t);
template __global__ void stage<float, __half>(const __half*, __half*, int64_t, int64_t);
template __global__ void stage<float, __nv_bfloat16>(const __nv_bfloat16*, __nv_bfloat16*, int64_t, int64_t);
template __global__ void stage<double, double>(const double*, double*, int64_t, int64_t);

// Host side: the budgets must stay under the per-block opt-in limit of each
// compute capability (CUDA C++ Programming Guide, "Compute Capabilities").
int main() {
    const int cases[][2] = {
        {75, 48},  {80, 163}, {86, 99},  {87, 163}, {89, 99},  {90, 227},
        {100, 227}, {103, 227}, {110, 227}, {120, 99}, {121, 99},
    };
    int failed = 0;
    for (const auto& c : cases) {
        const std::size_t budget = baracuda::smem_budget_for_arch(c[0]);
        if (budget > static_cast<std::size_t>(c[1]) * 1024u) {
            std::printf("sm_%d: budget %zu bytes exceeds the %d KB per-block limit\n", c[0], budget, c[1]);
            failed = 1;
        }
        const int64_t n = baracuda::smem_stage_max_n(4, 128, c[0]);
        if (n != static_cast<int64_t>((budget - 128) / 4)) failed = 1;
    }
    return failed;
}
