// SPDX-FileCopyrightText: 2026 Eric Evans
// SPDX-License-Identifier: MIT OR Apache-2.0
// Template instantiation of baracuda_smem_tile.cuh (SA-29). Compiled by
// tools/check-helper-instantiation.py; no kernel here is ever launched.
#include <cstdint>
#include "baracuda_smem_tile.cuh"

#include <cuda_fp16.h>
// TileT: tile element; G: global element; COLS % 4 == 0 selects the float4 path
// when both are float.
template <typename TileT, typename G, int ROWS, int COLS, int PAD>
__global__ void tile_io(const G* src, G* dst, int stride) {
    using Tile = baracuda::tile::SmemTile2D<TileT, ROWS, COLS, PAD>;
    static_assert(Tile::bytes() == ROWS * (COLS + PAD) * sizeof(TileT), "bytes");
    __shared__ Tile tile;
    baracuda::tile::tile_load_row_major<256>(tile, src, stride);
    baracuda::tile::tile_store_row_major<256>(dst, tile, stride);
    __syncthreads();
    baracuda::tile::tile_load_col_major<256>(tile, src, stride);
    const Tile& view = tile;
    dst[threadIdx.x] = static_cast<G>(view(0, 0));
}
template __global__ void tile_io<float, float, 16, 16, 1>(const float*, float*, int);
template __global__ void tile_io<float, float, 16, 15, 1>(const float*, float*, int);
template __global__ void tile_io<float, __half, 16, 16, 1>(const __half*, __half*, int);
template __global__ void tile_io<__half, __half, 16, 16, 0>(const __half*, __half*, int);
template __global__ void tile_io<double, double, 16, 16, 2>(const double*, double*, int);
