kind: **BREAKING**: take unpopped 0.68 (`baracuda-cuda-emit`, `baracuda-cuda-parse`, `baracuda-cuda-seam` are 0.68.0)
---
`unpopped`, `unpopped-vocab` and `unpopped-convert` move to `~0.68.1`, `fireline-grammar` and `fireline-synth` to `~0.16.0`, and the test-only `unpopped-cpu-c` and `fishstringer-slang-*` to `~0.68.1` and `~0.18.1`. No emitter source changed. Unpopped 0.68 adds an approximate cosine (`__cosf` now lifts to a `Qualified` node); the CUDA emitter still declines every `Qualified` node by name.
