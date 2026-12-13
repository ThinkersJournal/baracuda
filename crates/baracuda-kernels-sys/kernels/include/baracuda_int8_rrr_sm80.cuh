// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Shared templated kernel body for int8 RRR GEMM on sm_80.
//
// Parameters
//   InT       : `int8_t` (signed) or `uint8_t` (unsigned) input element.
//   OutT      : `int8_t` (signed) or `uint8_t` (unsigned) output element.
//               Conventionally matches `InT` for the alpha.16 SKUs.
//   BiasT     : `float` or `int32_t`. Ignored when `Act == None`.
//   Act       : Activation / bias selector (see baracuda_epilogue_int8.cuh).
//   SatCast   : function pointer to the saturating f32→OutT cast.
//
// Computes
//   D[i,j] = SatCast(activation(alpha * (A·B)[i,j] + beta * C[i,j] + bias[j]))
//
// Layout
//   A : row-major  [M, K], stride lda along K
//   B : row-major  [K, N], stride ldb along N   (the RRR case)
//   C : row-major  [M, N], stride ldc along N   (optional; null + beta=0 to skip)
//   D : row-major  [M, N], stride ldd along N
//   bias : [N] (optional, gated by `has_bias<Act>()`)
//
// Threadblock / register layout
//   M_TILE=64  N_TILE=64  K_TILE=32 ; 2 warps × 32 threads.
//   Each warp owns 32×64 of the M×N output tile.
//   Per-warp MMA grid: M_ITER=2 (× 16-row mma), N_ITER=8 (× 8-col mma).
//   Single K iteration per K-tile (K_TILE == K_MMA == 32).
//   smem layout: smem_A[2][M_TILE][K_TILE] (double-buffered),
//     smem_Bn[2][K_TILE][N_TILE] (double-buffered, B as it lies in gmem)
//     and smem_B[N_TILE][K_TILE] (K-contig, the form mma.sync.row.col
//     consumes; transposed from smem_Bn inside shared memory).
//   Loads: `cp.async` in 16-byte chunks, with the next K-tile in flight
//     while the current one is multiplied. A tile that is partial in K
//     (or, for B, in N), or an operand whose base pointer or leading
//     dimension is not 16-byte aligned, takes a zero-padding scalar path.
//
// Per-thread MMA register layout for m16n8k32 with s8/u8 multiplicands:
//   A : 4 b32 regs/thread, 4 K-adjacent bytes per b32
//   B : 2 b32 regs/thread, 4 K-adjacent bytes per b32
//   D : 4 s32 regs/thread, layout below in the epilogue section.
//
// PTX form differs only in the multiplicand encoding:
//   mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32 …  (signed)
//   mma.sync.aligned.m16n8k32.row.col.satfinite.s32.u8.u8.s32 …  (unsigned)
//
// This header is `#include`d by the four `gemm_{s8,u8}_rrr_sm80{,_bias}.cu`
// files which instantiate the matching combination and expose the
// extern "C" launcher.

#pragma once

#include <cstdint>
#include <cuda_runtime.h>
#include <type_traits>

#include "baracuda_cp_async.cuh"
#include "baracuda_dtype.cuh"
#include "baracuda_epilogue_int8.cuh"

namespace baracuda {

constexpr int M_TILE = 64;
constexpr int N_TILE = 64;
constexpr int K_TILE = 32;

constexpr int M_MMA = 16;
constexpr int N_MMA = 8;
constexpr int K_MMA = 32;

constexpr int NUM_WARPS = 2;
constexpr int NUM_THREADS = NUM_WARPS * 32;

constexpr int M_WARP = M_TILE / NUM_WARPS;   // 32
constexpr int N_WARP = N_TILE;               // 64
constexpr int M_ITER = M_WARP / M_MMA;       // 2
constexpr int N_ITER = N_WARP / N_MMA;       // 8

// mma.sync wrappers, parameterized on the input element type. The s8
// and u8 forms differ only in the `.s8` vs `.u8` operand tags.
template <typename InT>
__device__ __forceinline__ void mma_m16n8k32_satfinite(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int32_t &d0, int32_t &d1, int32_t &d2, int32_t &d3);

template <>
__device__ __forceinline__ void mma_m16n8k32_satfinite<int8_t>(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int32_t &d0, int32_t &d1, int32_t &d2, int32_t &d3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1)
    );
}

template <>
__device__ __forceinline__ void mma_m16n8k32_satfinite<uint8_t>(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int32_t &d0, int32_t &d1, int32_t &d2, int32_t &d3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.satfinite.s32.u8.u8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1)
    );
}

// Saturating f32→OutT cast trampoline. Specialized for s8 / u8 outputs
// so the `__float2int_rn`+clamp lives in one place (baracuda_dtype.cuh).
template <typename OutT>
__device__ __forceinline__ OutT sat_cast_from_f32(float x);

template <>
__device__ __forceinline__ int8_t sat_cast_from_f32<int8_t>(float x) {
    return sat_cast_f32_to_s8(x);
}

template <>
__device__ __forceinline__ uint8_t sat_cast_from_f32<uint8_t>(float x) {
    return sat_cast_f32_to_u8(x);
}

// Issue the loads of the K-tile starting at `kt`: A into `smem_A`, B (not yet
// transposed) into `smem_Bn`. The `cp.async` copies are complete only after
// `cp_async::wait_all()`; the scalar path is complete on return.
template <typename InT>
__device__ __forceinline__ void load_int8_k_tile(
    int tid, int row0, int col0, int kt,
    int M, int N, int K,
    const InT * __restrict__ A, int64_t lda,
    const InT * __restrict__ B, int64_t ldb,
    InT (&smem_A)[M_TILE][K_TILE],
    InT (&smem_Bn)[K_TILE][N_TILE]
) {
    constexpr int CHUNK = 16;
    const int k_lim = (K - kt) < K_TILE ? (K - kt) : K_TILE;

    // A: M_TILE * K_TILE bytes, two chunks per row.
    const bool a_async = k_lim == K_TILE &&
        ((reinterpret_cast<uintptr_t>(A) | static_cast<uintptr_t>(lda)) % CHUNK) == 0;
    if (a_async) {
        #pragma unroll
        for (int c = tid; c < M_TILE * K_TILE / CHUNK; c += NUM_THREADS) {
            const int row = c / (K_TILE / CHUNK);
            const int kk = (c % (K_TILE / CHUNK)) * CHUNK;
            if (row0 + row < M) {
                cp_async::cp_async<CHUNK>(
                    &smem_A[row][kk], &A[(int64_t)(row0 + row) * lda + kt + kk]);
            } else {
                *reinterpret_cast<uint4 *>(&smem_A[row][kk]) = make_uint4(0, 0, 0, 0);
            }
        }
    } else {
        // Each thread loads one row.
        #pragma unroll
        for (int kk = 0; kk < K_TILE; ++kk) {
            InT v = (InT)0;
            if (row0 + tid < M && kk < k_lim) v = A[(int64_t)(row0 + tid) * lda + kt + kk];
            smem_A[tid][kk] = v;
        }
    }

    // B: K_TILE * N_TILE bytes, four chunks per row.
    const bool b_async = k_lim == K_TILE && col0 + N_TILE <= N &&
        ((reinterpret_cast<uintptr_t>(B) | static_cast<uintptr_t>(ldb)) % CHUNK) == 0;
    if (b_async) {
        #pragma unroll
        for (int c = tid; c < K_TILE * N_TILE / CHUNK; c += NUM_THREADS) {
            const int kk = c / (N_TILE / CHUNK);
            const int col = (c % (N_TILE / CHUNK)) * CHUNK;
            cp_async::cp_async<CHUNK>(
                &smem_Bn[kk][col], &B[(int64_t)(kt + kk) * ldb + col0 + col]);
        }
    } else {
        // Each thread loads one column.
        #pragma unroll
        for (int kk = 0; kk < K_TILE; ++kk) {
            InT v = (InT)0;
            if (col0 + tid < N && kk < k_lim) v = B[(int64_t)(kt + kk) * ldb + col0 + tid];
            smem_Bn[kk][tid] = v;
        }
    }
}

// smem_B[n][k] = smem_Bn[k][n], as 4x4 byte blocks of four 32-bit words.
template <typename InT>
__device__ __forceinline__ void transpose_int8_b_tile(
    int tid,
    const InT (&smem_Bn)[K_TILE][N_TILE],
    InT (&smem_B)[N_TILE][K_TILE]
) {
    constexpr int K_BLOCKS = K_TILE / 4;
    constexpr int N_BLOCKS = N_TILE / 4;
    #pragma unroll
    for (int b = tid; b < K_BLOCKS * N_BLOCKS; b += NUM_THREADS) {
        const int k0 = (b / N_BLOCKS) * 4;
        const int n0 = (b % N_BLOCKS) * 4;
        uint32_t w[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            w[i] = *reinterpret_cast<const uint32_t *>(&smem_Bn[k0 + i][n0]);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t t =
                ((w[0] >> (8 * j)) & 0xffu) |
                (((w[1] >> (8 * j)) & 0xffu) << 8) |
                (((w[2] >> (8 * j)) & 0xffu) << 16) |
                (((w[3] >> (8 * j)) & 0xffu) << 24);
            *reinterpret_cast<uint32_t *>(&smem_B[n0 + j][k0]) = t;
        }
    }
}

// ============================================================================
// Templated GEMM kernel.
// ============================================================================
template <typename InT, typename OutT, typename BiasT, Activation Act>
__global__ void gemm_int8_rrr_sm80_kernel(
    int M, int N, int K,
    const InT * __restrict__ A, int64_t lda,
    const InT * __restrict__ B, int64_t ldb,
    const OutT * __restrict__ C, int64_t ldc,
    OutT * __restrict__ D, int64_t ldd,
    const BiasT * __restrict__ bias,
    float alpha, float beta
) {
    static_assert(std::is_same<InT, int8_t>::value || std::is_same<InT, uint8_t>::value,
                  "InT must be int8_t or uint8_t");

    const int bm = blockIdx.y;
    const int bn = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid / 32;
    const int lane = tid % 32;

    const int row0 = bm * M_TILE;
    const int col0 = bn * N_TILE;

    __shared__ __align__(16) InT smem_A[2][M_TILE][K_TILE];
    __shared__ __align__(16) InT smem_Bn[2][K_TILE][N_TILE];
    __shared__ __align__(16) InT smem_B[N_TILE][K_TILE];

    int32_t acc[M_ITER][N_ITER][4];
    #pragma unroll
    for (int mi = 0; mi < M_ITER; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < N_ITER; ++ni) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) acc[mi][ni][r] = 0;
        }
    }

    load_int8_k_tile<InT>(tid, row0, col0, 0, M, N, K, A, lda, B, ldb,
                          smem_A[0], smem_Bn[0]);
    cp_async::commit();

    int buf = 0;
    for (int kt = 0; kt < K; kt += K_TILE) {
        // Only the current tile's copies are outstanding here.
        cp_async::wait_all();
        __syncthreads();
        transpose_int8_b_tile<InT>(tid, smem_Bn[buf], smem_B);
        __syncthreads();

        if (kt + K_TILE < K) {
            load_int8_k_tile<InT>(tid, row0, col0, kt + K_TILE, M, N, K, A, lda, B, ldb,
                                  smem_A[buf ^ 1], smem_Bn[buf ^ 1]);
            cp_async::commit();
        }

        // ----------------------------------------------------------------
        // MMA pass. K_TILE == K_MMA, so one mma per (mi, ni) per K-tile.
        // ----------------------------------------------------------------
        #pragma unroll
        for (int mi = 0; mi < M_ITER; ++mi) {
            const int frag_m0 = warp_id * M_WARP + mi * M_MMA;

            const int ar = lane / 4;
            const int ac = (lane % 4) * 4;

            const uint32_t a0 =
                *reinterpret_cast<const uint32_t *>(&smem_A[buf][frag_m0 + ar][ac]);
            const uint32_t a1 =
                *reinterpret_cast<const uint32_t *>(&smem_A[buf][frag_m0 + ar + 8][ac]);
            const uint32_t a2 =
                *reinterpret_cast<const uint32_t *>(&smem_A[buf][frag_m0 + ar][ac + 16]);
            const uint32_t a3 =
                *reinterpret_cast<const uint32_t *>(&smem_A[buf][frag_m0 + ar + 8][ac + 16]);

            #pragma unroll
            for (int ni = 0; ni < N_ITER; ++ni) {
                const int bk0 = (lane % 4) * 4;
                const int bn0 = lane / 4;
                const int frag_n0 = ni * N_MMA;

                const uint32_t b0 =
                    *reinterpret_cast<const uint32_t *>(&smem_B[frag_n0 + bn0][bk0]);
                const uint32_t b1 =
                    *reinterpret_cast<const uint32_t *>(&smem_B[frag_n0 + bn0][bk0 + 16]);

                mma_m16n8k32_satfinite<InT>(
                    a0, a1, a2, a3,
                    b0, b1,
                    acc[mi][ni][0], acc[mi][ni][1],
                    acc[mi][ni][2], acc[mi][ni][3]);
            }
        }

        __syncthreads();
        buf ^= 1;
    }

    // ----------------------------------------------------------------
    // Epilogue: alpha * acc + (beta * C) + (bias) → activation → sat-cast → store.
    //
    // D-fragment register layout per thread (m16n8 s32):
    //   d0 = D_frag[lane/4    ][(lane%4)*2    ]
    //   d1 = D_frag[lane/4    ][(lane%4)*2 + 1]
    //   d2 = D_frag[lane/4 + 8][(lane%4)*2    ]
    //   d3 = D_frag[lane/4 + 8][(lane%4)*2 + 1]
    // ----------------------------------------------------------------
    #pragma unroll
    for (int mi = 0; mi < M_ITER; ++mi) {
        const int frag_m0 = warp_id * M_WARP + mi * M_MMA;
        #pragma unroll
        for (int ni = 0; ni < N_ITER; ++ni) {
            const int frag_n0 = ni * N_MMA;
            const int r = lane / 4;
            const int c = (lane % 4) * 2;

            const int row_top = row0 + frag_m0 + r;
            const int row_bot = row0 + frag_m0 + r + 8;
            const int col_l   = col0 + frag_n0 + c;
            const int col_r   = col0 + frag_n0 + c + 1;

            float v0 = alpha * (float)acc[mi][ni][0];
            float v1 = alpha * (float)acc[mi][ni][1];
            float v2 = alpha * (float)acc[mi][ni][2];
            float v3 = alpha * (float)acc[mi][ni][3];

            if (beta != 0.0f && C != nullptr) {
                if (row_top < M && col_l < N) v0 += beta * (float)C[(int64_t)row_top * ldc + col_l];
                if (row_top < M && col_r < N) v1 += beta * (float)C[(int64_t)row_top * ldc + col_r];
                if (row_bot < M && col_l < N) v2 += beta * (float)C[(int64_t)row_bot * ldc + col_l];
                if (row_bot < M && col_r < N) v3 += beta * (float)C[(int64_t)row_bot * ldc + col_r];
            }

            if constexpr (has_bias<Act>()) {
                if (col_l < N) {
                    float bl = bias_to_f32<BiasT>(bias[col_l]);
                    v0 += bl;
                    v2 += bl;
                }
                if (col_r < N) {
                    float br = bias_to_f32<BiasT>(bias[col_r]);
                    v1 += br;
                    v3 += br;
                }
            }

            // Activation. For Act ∈ {None, Bias} this compiles to a pass-through.
            v0 = apply_activation_f32<Act>(v0);
            v1 = apply_activation_f32<Act>(v1);
            v2 = apply_activation_f32<Act>(v2);
            v3 = apply_activation_f32<Act>(v3);

            if (row_top < M && col_l < N) D[(int64_t)row_top * ldd + col_l] = sat_cast_from_f32<OutT>(v0);
            if (row_top < M && col_r < N) D[(int64_t)row_top * ldd + col_r] = sat_cast_from_f32<OutT>(v1);
            if (row_bot < M && col_l < N) D[(int64_t)row_bot * ldd + col_l] = sat_cast_from_f32<OutT>(v2);
            if (row_bot < M && col_r < N) D[(int64_t)row_bot * ldd + col_r] = sat_cast_from_f32<OutT>(v3);
        }
    }
}

// Host-side launcher. Templated on the same parameters as the kernel.
// `m, n, k` are int32; the kernel uses int64 strides internally.
template <typename InT, typename OutT, typename BiasT, Activation Act>
int32_t launch_gemm_int8_rrr_sm80(
    int32_t m, int32_t n, int32_t k,
    const void *a, int64_t lda,
    const void *b, int64_t ldb,
    const void *c, int64_t ldc,
    void *d, int64_t ldd,
    const void *bias,
    float alpha, float beta,
    void *stream
) {
    if (m <= 0 || n <= 0 || k <= 0) return 2;

    dim3 grid((unsigned)((n + N_TILE - 1) / N_TILE),
              (unsigned)((m + M_TILE - 1) / M_TILE),
              1u);
    dim3 block((unsigned)NUM_THREADS, 1u, 1u);

    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);

    gemm_int8_rrr_sm80_kernel<InT, OutT, BiasT, Act><<<grid, block, 0, s>>>(
        m, n, k,
        reinterpret_cast<const InT *>(a), lda,
        reinterpret_cast<const InT *>(b), ldb,
        reinterpret_cast<const OutT *>(c), ldc,
        reinterpret_cast<OutT *>(d), ldd,
        reinterpret_cast<const BiasT *>(bias),
        alpha, beta
    );

    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : 5;
}

} // namespace baracuda
