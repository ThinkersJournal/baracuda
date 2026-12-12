kind: **BREAKING**: take unpopped 0.112, fireline 0.21, fishstringer 0.26; emit/parse/seam 0.112.0
---
`unpopped`, `unpopped-vocab`, `unpopped-convert` and `unpopped-cpu-c` move to `~0.112`, `fireline-announce`,
`fireline-grammar` and `fireline-synth` to `~0.21`, and `fishstringer-slang-emit` / `-parse` to `~0.26`.
`baracuda-cuda-emit`, `-cuda-parse` and `-cuda-seam` are 0.112.0, following the Unpopped they build against. Public
signatures that carry `unpopped` or `unpopped-vocab` types change with them.

In the CUDA emitter: `QualOp::Sin` and `Tan` are spelled at f32 / f32s (`approx` as `__sinf` / `__tanf`); `Im2Col` reads
`pad_lo`; `ScalarExpr::Aggregate`, `Field` and `ExternPure` decline by name, as do `tcgen05.mma` with an output-lane
disable vector or the block-scaled form. `ElementKind::Fp8E4M3B15` is handled as a reserved one-byte kind in
`baracuda-kernels` and `baracuda-cutlass`; no CUTLASS SKU produces it.

`unpopped-convert` 0.112 lifts an ascending reduction or scan loop only when it starts at 0, so the CUDA frontend
now declines `acc = in0[0]; for (i = 1; ...)`, which it lifted before.
