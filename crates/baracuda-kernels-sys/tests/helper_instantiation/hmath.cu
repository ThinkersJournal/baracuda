// SPDX-FileCopyrightText: 2026 Eric Evans
// SPDX-License-Identifier: MIT OR Apache-2.0
// Template instantiation of baracuda_hmath.cuh (SA-29). Compiled by
// tools/check-helper-instantiation.py; no kernel here is ever launched.
#include <cstdint>
#include "baracuda_hmath.cuh"

template <typename H>
__global__ void scalar(const H* x, H* y) {
    namespace hm = baracuda::hmath;
    y[0] = hm::hadd(x[0], x[1]);
    y[1] = hm::hsub(x[0], x[1]);
    y[2] = hm::hmul(x[0], x[1]);
    y[3] = hm::hfma(x[0], x[1], x[2]);
    y[4] = hm::hexp(x[0]);
    y[5] = hm::hlog(x[0]);
    y[6] = hm::htanh(x[0]);
    y[7] = hm::hsigmoid(x[0]);
    y[8] = hm::hsqrt(x[0]);
}
template <typename H2>
__global__ void packed(const H2* x, H2* y) {
    namespace hm = baracuda::hmath;
    y[0] = hm::hadd2(x[0], x[1]);
    y[1] = hm::hmul2(x[0], x[1]);
    y[2] = hm::hfma2(x[0], x[1], x[2]);
}
template __global__ void scalar<__half>(const __half*, __half*);
template __global__ void scalar<__nv_bfloat16>(const __nv_bfloat16*, __nv_bfloat16*);
template __global__ void packed<__half2>(const __half2*, __half2*);
template __global__ void packed<__nv_bfloat162>(const __nv_bfloat162*, __nv_bfloat162*);
