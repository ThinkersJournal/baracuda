kind: feat(cuda-emit): 16-bit float values in the kernel layer
---
`baracuda-cuda-emit` 0.75.1. `Cuda::lower_kernel` now lowers `F16` and `Bf16` buffers (`__half`, `__nv_bfloat16`, with `cuda_fp16.h` / `cuda_bf16.h`) and
locals: a value is loaded, held and stored. Its arithmetic and comparisons are declined by name; scalar parameters and
arrays of these types stay declined. A collective on a half value is refused by unpopped's checker
(`CollectiveUnsupported`, unpopped 0.69), so the half part of ROADMAP S13 waits on Unpopped. Verified: `tests/half_values.rs`,
device copy of both types against `unpopped`'s oracle, 128 lane bit patterns (zeros, infinities, NaN payloads), RTX 4070
(sm_89), driver 621.47.
