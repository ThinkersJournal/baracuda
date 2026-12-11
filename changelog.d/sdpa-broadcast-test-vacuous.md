kind: the CUDA emitter spells `Qualified` operations; a flash SDPA test can now fail
---
`flash_sdpa_f16_full_mqa_broadcast_route_large_fa2` compared its output with an absolute floor of 0.094 while every
expected value was below 0.022 (computed on the host), so an all-zero output passed (ROADMAP SA-17). The test values
are now offset by 0.5, and the shared case asserts the reference is more than twice the floor. Test-only. Verified on
sm_89 (RTX 4070 Laptop, driver 621.47): `flash_sdpa_smoke` 7 of 7 pass; with the broadcast output zeroed, both
broadcast cases fail and the other 5 pass.

`baracuda-cuda-emit` now lowers `ScalarExpr::Qualified` (rounding mode, flush-to-zero, approximate) at f32 / f32s,
and a rounding mode at f64, where it declined before (ROADMAP SA-46). A rounding mode is the intrinsic that carries it
(`__fadd_rd`, `__dsqrt_ru`, ...); `ftz` flushes each operand and the result; `approx` is the PTX fast instruction for
`Sqrt`, `Rsqrt`, `Recip`, `Exp2` and `Log2` and `__cosf` for `Cos`, while `Div` stays exact because `div.approx.f32` is
documented only for divisors up to 2^126. f16 / bf16 elementwise bodies take a rounding mode on `Add`, `Sub`, `Mul`,
`Div` and `Sqrt` (the `f32` intrinsic, then the conversion under the same mode); `ftz`, `approx` and `Fma` there
decline by name. Verified on sm_89 (RTX 4070 Laptop, driver
621.47): `typed_exprs` 10 of 10, directed rounding and flush-to-zero bit for bit against the Unpopped oracle, the
approximate forms inside `unpopped::numerics::approx_within`.
