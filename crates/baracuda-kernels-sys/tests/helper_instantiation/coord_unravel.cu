// SPDX-FileCopyrightText: 2026 Eric Evans
// SPDX-License-Identifier: MIT OR Apache-2.0
// Template instantiation of baracuda_coord_unravel.cuh (SA-29). Compiled by
// tools/check-helper-instantiation.py; no kernel here is ever launched.
#include <cstdint>
#include "baracuda_coord_unravel.cuh"

// A caller-owned descriptor pair, as the header says kernels may pass.
struct OwnShape { int32_t v[8]; };
struct OwnStride { int64_t v[8]; };

template <typename Shape, typename Stride>
__global__ void unravel(int32_t rank, Shape shape, Stride a, Stride b, Stride c, Stride d, int64_t* y) {
    using namespace baracuda::coord;
    int64_t i = threadIdx.x, o0, o1, o2, o3;
    y[0] = unravel_offset_1(i, rank, shape, a);
    unravel_offsets_2(i, rank, shape, a, b, o0, o1);
    y[1] = o0 + o1;
    unravel_offsets_3(i, rank, shape, a, b, c, o0, o1, o2);
    y[2] = o0 + o1 + o2;
    unravel_offsets_4(i, rank, shape, a, b, c, d, o0, o1, o2, o3);
    y[3] = o0 + o1 + o2 + o3;
}
using baracuda::coord::DimsI32;
using baracuda::coord::DimsI64;
template __global__ void unravel<DimsI32, DimsI32>(int32_t, DimsI32, DimsI32, DimsI32, DimsI32, DimsI32, int64_t*);
template __global__ void unravel<DimsI32, DimsI64>(int32_t, DimsI32, DimsI64, DimsI64, DimsI64, DimsI64, int64_t*);
template __global__ void unravel<OwnShape, OwnStride>(int32_t, OwnShape, OwnStride, OwnStride, OwnStride, OwnStride, int64_t*);
