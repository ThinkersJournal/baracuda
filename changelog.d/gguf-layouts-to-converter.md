kind: `baracuda-cuda-parse` supplies the GGUF block layouts to the converter
---
`baracuda_cuda_parse::with_gguf_layouts` (and `gguf_struct_layouts`) state the 11 GGUF `block_*` structs of `baracuda_gguf.cuh` to `LiftContext::with_struct_layout`, with the `sizeof` and `offsetof` of the `nvcc` harness in `docs/gguf-layouts`; a test compares the table with that output. `unpopped-convert` is now required at `~0.67.9`, the first with that method. The walker declines a kernel that writes a buffer it reads through a layout.
