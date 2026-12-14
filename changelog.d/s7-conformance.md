kind: additive: the CUDA emitter runs Unpopped's conformance corpus and lowers exact float unary operators
---
`baracuda-cuda-emit` gains `tests/conformance.rs` (ROADMAP S7): one command lowers each `unpopped::launch_cases` kernel, runs it on the GPU and compares every buffer with the interpreter's bytes. The kernel layer now lowers `Neg`, `Abs`, `Sqrt`, `Floor`, `Ceil`, `Trunc` and `Round` (ties to even) on `F32` and `F64`; the other unary operators and integer operands are still refused by name. Run on an sm_89 GPU: all 11 cases and the seven operators agree.
