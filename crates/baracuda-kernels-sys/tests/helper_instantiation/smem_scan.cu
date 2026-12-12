// SPDX-FileCopyrightText: 2026 Eric Evans
// SPDX-License-Identifier: MIT OR Apache-2.0
// Template instantiation of baracuda_smem_scan.cuh (SA-29). Compiled by
// tools/check-helper-instantiation.py; no kernel here is ever launched.
#include <cstdint>
#include "baracuda_smem_scan.cuh"

__global__ void scans_f32(const float* x, float* y) {
    using namespace baracuda::scan;
    __shared__ float warp_buf[32];
    float v = x[threadIdx.x];
    y[0] = warp_scan_inclusive_sum_f32(v);
    y[1] = warp_scan_inclusive_max_f32(v);
    y[2] = warp_scan_inclusive_min_f32(v);
    y[3] = block_scan_inclusive_sum_f32(v, warp_buf);
    y[4] = block_scan_inclusive_max_f32(v, warp_buf);
    y[5] = block_scan_inclusive_min_f32(v, warp_buf);
    y[6] = block_scan_exclusive_sum_f32(v, warp_buf);
}
__global__ void scans_f64(const double* x, double* y) {
    using namespace baracuda::scan;
    __shared__ double warp_buf[32];
    double v = x[threadIdx.x];
    y[0] = warp_scan_inclusive_sum_f64(v);
    y[1] = block_scan_inclusive_sum_f64(v, warp_buf);
    y[2] = block_scan_exclusive_sum_f64(v, warp_buf);
}
