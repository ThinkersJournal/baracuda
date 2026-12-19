// SPDX-FileCopyrightText: 2026 Eric Evans (MIT OR Apache-2.0)
// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Compiled harness: prints sizeof, alignof and offsetof of every field of the pointee structs that
// the write_slice, fft scale and fp8 sort kernels take by pointer, as nvcc lays them out.
// Build: nvcc -std=c++17 -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH -I crates/baracuda-kernels-sys/kernels/include docs/census-layouts/layout_harness.cu -o layout_harness
// Output lines: STRUCT <name> sizeof=<n> alignof=<n> / FIELD <name> <field> offset=<n> elem=<c type> count=<n> bytes=<n>
// Control: ctl { uint8_t a; uint32_t b; } must print sizeof=8, a@0, b@4.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include "baracuda_fft.cuh"
#include "baracuda_write_slice.cuh"
#include "baracuda_sort.cuh"
using namespace baracuda::fft;
using namespace baracuda::write_slice;
using baracuda::sort::Fp8E4M3Sort;

struct ctl { uint8_t a; uint32_t b; };

#define S(T) std::printf("STRUCT %s sizeof=%zu alignof=%zu\n", #T, sizeof(T), alignof(T))
#define F(T, f, ELEM, N) std::printf("FIELD %s %s offset=%zu elem=%s count=%d bytes=%zu\n", #T, #f, offsetof(T, f), ELEM, (int)(N), sizeof(((T*)0)->f))

int main() {
    S(ctl); F(ctl, a, "uint8_t", 1); F(ctl, b, "uint32_t", 1);
    S(Complex32); F(Complex32, x, "float", 1); F(Complex32, y, "float", 1);
    S(Complex64); F(Complex64, x, "double", 1); F(Complex64, y, "double", 1);
    S(Blob1); F(Blob1, bytes, "uint8_t", 1);
    S(Blob2); F(Blob2, bytes, "uint16_t", 1);
    S(Blob4); F(Blob4, bytes, "uint32_t", 1);
    S(Blob8); F(Blob8, bytes, "uint64_t", 1);
    S(Blob16); F(Blob16, lo, "uint64_t", 1); F(Blob16, hi, "uint64_t", 1);
    S(Fp8E4M3Sort); F(Fp8E4M3Sort, bits, "uint8_t", 1);
    return 0;
}
