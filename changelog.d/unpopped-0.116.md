kind: **BREAKING**: unpopped 0.116.8 and fishstringer 0.28
---
- `unpopped`, `unpopped-vocab`, `unpopped-convert`, `unpopped-cpu-c` `~0.112` to `~0.116.8`; `fishstringer-slang-*` `~0.26` to `~0.28`. `fireline-*` `~0.21` to `~0.22`.
- `mma.sp` atoms are now the ones `MmaAtom::nvidia_m16n8k16_sparse_{f16,bf16}_f32` build. A sparse atom built by hand over the dense `mma.sync` name is declined.
- `extern_asm_cuda` declines a declaration with memory operands (`ExternDecl::mem`), by name.
- A reduction seeded from element 0 with the loop from 1 now lifts (unpopped-convert); it was declined.
- `baracuda-cuda-emit`, `baracuda-cuda-parse` and `baracuda-cuda-seam` are 0.116.0, following the unpopped line they work with.
