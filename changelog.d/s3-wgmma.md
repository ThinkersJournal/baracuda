kind: **Added**: the CUDA emitter lowers the `wgmma` statements (sm_90a)
---
`baracuda-cuda-emit`: `WgmmaFence`, `Wgmma`, `WgmmaCommit` and `WgmmaWait` lower (ROADMAP S3): `m64nNk16` for `F16` / `Bf16` operands in unswizzled `Canonical` layouts, K-major or MN-major, with an `F32` accumulator and matrix descriptors derived from the allocation and layout. Other forms are refused by name. NVRTC and `ptxas -arch=sm_90a` accept the output; it has not run on hardware (none here).
