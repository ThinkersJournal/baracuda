// SPDX-FileCopyrightText: 2026 Eric Evans       (MIT OR Apache-2.0)
// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Indexed matrix-vector multiply over a stack of BF16 weights:
//
//   output[r, row] = sum_k weights[ids[r], row, k] * activations[r, k]
//
// weights     BF16 [n_stack, n_rows, n_cols], one flat array
// activations f32  [n_dispatch, n_cols]
// ids         u32  [n_dispatch]
// output      f32  [n_dispatch, n_rows]
//
// A dispatch whose id is not below n_stack gets a row of NaN.
//
// One warp per (dispatch, row). Grid: x = row, y = dispatch. The y extent of a
// CUDA grid is at most 65535, so the launcher issues one launch per chunk.

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

extern "C" __global__ void baracuda_mmvq_indexed_bf16_f32_kernel(
    const __nv_bfloat16 * __restrict__ weights,
    const float * __restrict__ activations,
    const uint32_t * __restrict__ ids,
    float * __restrict__ output,
    uint32_t n_stack, int n_rows, int n_cols)
{
    const int row = blockIdx.x;
    const int r = blockIdx.y;
    const int tid = threadIdx.x;
    const uint32_t id = ids[r];

    float * dst = output + (int64_t)r * n_rows + row;
    if (id >= n_stack) {
        if (tid == 0) *dst = __int_as_float(0x7fc00000);
        return;
    }

    const __nv_bfloat16 * w = weights + ((int64_t)id * n_rows + row) * n_cols;
    const float * x = activations + (int64_t)r * n_cols;

    float sum = 0.0f;
    for (int k = tid; k < n_cols; k += 32) {
        sum += __bfloat162float(w[k]) * x[k];
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        sum += __shfl_xor_sync(0xffffffff, sum, mask, 32);
    }
    if (tid == 0) *dst = sum;
}

// Returns 0 on success, 2 for invalid dimensions or a null pointer, 5 when a
// launch fails.
extern "C" int32_t baracuda_kernels_mmvq_indexed_bf16_f32_run(
    int32_t n_stack, int32_t n_rows, int32_t n_cols, int32_t n_dispatch,
    const void * weights, const float * activations, const uint32_t * ids,
    float * output, void * stream)
{
    if (n_stack < 0 || n_rows < 0 || n_cols < 0 || n_dispatch < 0) return 2;
    if (n_rows == 0 || n_dispatch == 0) return 0;
    if (!ids || !output) return 2;
    if (n_stack > 0 && n_cols > 0 && (!weights || !activations)) return 2;

    const int max_grid_y = 65535;
    for (int32_t done = 0; done < n_dispatch;) {
        const int32_t left = n_dispatch - done;
        const int32_t chunk = left < max_grid_y ? left : max_grid_y;
        baracuda_mmvq_indexed_bf16_f32_kernel<<<dim3(n_rows, chunk), 32, 0,
                                                (cudaStream_t)stream>>>(
            static_cast<const __nv_bfloat16 *>(weights),
            activations + (int64_t)done * n_cols,
            ids + done,
            output + (int64_t)done * n_rows,
            (uint32_t)n_stack, n_rows, n_cols);
        if (cudaPeekAtLastError() != cudaSuccess) return 5;
        done += chunk;
    }
    return 0;
}
