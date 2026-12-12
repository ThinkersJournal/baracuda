// SPDX-FileCopyrightText: 2026 Eric Evans
// SPDX-License-Identifier: MIT OR Apache-2.0
// Template instantiation of baracuda_block_atomic.cuh (SA-29). Compiled by
// tools/check-helper-instantiation.py; no kernel here is ever launched.
#include <cstdint>
#include "baracuda_block_atomic.cuh"

template <typename T>
__global__ void merge(T* out, const T* x) {
    T v = x[threadIdx.x];
    baracuda::atomic::add<T>(&out[0], v);
    baracuda::atomic::max<T>(&out[1], v);
    baracuda::atomic::min<T>(&out[2], v);
    baracuda::atomic::mul<T>(&out[3], v);
}
template __global__ void merge<float>(float*, const float*);
template __global__ void merge<double>(double*, const double*);
template __global__ void merge<__half>(__half*, const __half*);
template __global__ void merge<__nv_bfloat16>(__nv_bfloat16*, const __nv_bfloat16*);
template __global__ void merge<int>(int*, const int*);
template __global__ void merge<unsigned int>(unsigned int*, const unsigned int*);
template __global__ void merge<long long>(long long*, const long long*);
template __global__ void merge<unsigned long long>(unsigned long long*, const unsigned long long*);
