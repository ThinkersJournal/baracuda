# Struct layouts for the Unpopped census, as nvcc lays them out

Derived by a COMPILED harness, not by reading the source: [`layout_harness.cu`](layout_harness.cu) includes
`baracuda_fft.cuh`, `baracuda_write_slice.cuh` and `baracuda_sort.cuh` from `crates/baracuda-kernels-sys/kernels/include`
and prints `sizeof`, `alignof` and `offsetof` per field; raw output in [`layout_harness.out`](layout_harness.out)
(`STRUCT`/`FIELD` lines, the same shape as `docs/gguf-layouts/layout_harness.out`).

- Compiler: nvcc release 13.5, V13.5.79, host MSVC cl.exe, `-std=c++17`, x86-64 Windows, run 2026-12-19, headers at origin/main f3e28d6a7.
- Control: `ctl { uint8_t a; uint32_t b; }` printed sizeof=8, `a`@0, `b`@4, as predicted before the run.

| struct | sizeof | alignof | fields | kernels that take a pointer to it |
|---|---|---|---|---|
| `Complex32` | 8 | 4 | `x` @0 float, `y` @4 float | `scale_inplace_c32_kernel` |
| `Complex64` | 16 | 8 | `x` @0 double, `y` @8 double | `scale_inplace_c64_kernel` |
| `Blob1` | 1 | 1 | `bytes` @0 uint8_t | `write_slice_byte_kernel`, `write_slice_byte_doff_kernel` |
| `Blob2` | 2 | 2 | `bytes` @0 uint16_t | same two |
| `Blob4` | 4 | 4 | `bytes` @0 uint32_t | same two |
| `Blob8` | 8 | 8 | `bytes` @0 uint64_t | same two |
| `Blob16` | 16 | 8 | `lo` @0 uint64_t, `hi` @8 uint64_t | `write_slice_byte_kernel` |
| `Fp8E4M3Sort` | 1 | 1 | `bits` @0 uint8_t | `sort_block_kernel` (two instantiations of the argsort macro at `kernels/sort/sort.cu:40`) |

These are the 13 instantiations Unpopped's census reports as failing for want of a struct layout (corpus f3e28d6a): 2 + 5 + 4 + 2.
Pass them through `LiftContext::with_struct_layout`. Only `Fp8E4M3Sort` has member functions; the layout is its one data member.
