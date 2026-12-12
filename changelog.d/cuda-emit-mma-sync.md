kind: `baracuda-cuda-emit` lowers dense and 2:4 sparse `mma.sync`
---
In the CUDA emitter: `Stmt::Mma` lowers for the dense `mma.sync.aligned` atoms with an `f32` accumulator
(`m16n8k16` and `m16n8k8` with f16 or bf16 inputs, `m16n8k8` and `m16n8k4` with tf32 inputs), sm_80 or newer, and a
16-bit float `Private` array may be declared. The 2:4 sparse `m16n8k16` atoms (f16, bf16) lower to
`mma.sp::ordered_metadata` (PTX ISA 8.5 toolchain), with the fragment layouts stated in the `mma_sync` module docs.
Every other atom is declined by name.
