// SPDX-FileCopyrightText: 2026 Eric Evans
// SPDX-License-Identifier: MIT OR Apache-2.0
// Template instantiation of baracuda_dtype_promote.cuh (SA-29). Compiled by
// tools/check-helper-instantiation.py; no kernel here is ever launched.
#include <cstdint>
#include "baracuda_dtype_promote.cuh"

template <typename T>
__global__ void float_lanes(const T* x, T* y) {
    y[0] = baracuda::store_from_f32<T>(baracuda::load_as_f32<T>(x[0]));
    y[1] = baracuda::store_from_f64<T>(baracuda::load_as_f64<T>(x[1]));
}
template <typename T>
__global__ void int_lane(const T* x, T* y) {
    y[0] = baracuda::store_from_i64<T>(baracuda::load_as_i64<T>(x[0]));
}
template __global__ void float_lanes<float>(const float*, float*);
template __global__ void float_lanes<double>(const double*, double*);
template __global__ void float_lanes<__half>(const __half*, __half*);
template __global__ void float_lanes<__nv_bfloat16>(const __nv_bfloat16*, __nv_bfloat16*);
template __global__ void int_lane<int8_t>(const int8_t*, int8_t*);
template __global__ void int_lane<uint8_t>(const uint8_t*, uint8_t*);
template __global__ void int_lane<int16_t>(const int16_t*, int16_t*);
template __global__ void int_lane<uint16_t>(const uint16_t*, uint16_t*);
template __global__ void int_lane<int32_t>(const int32_t*, int32_t*);
template __global__ void int_lane<uint32_t>(const uint32_t*, uint32_t*);
template __global__ void int_lane<int64_t>(const int64_t*, int64_t*);
template __global__ void int_lane<uint64_t>(const uint64_t*, uint64_t*);
