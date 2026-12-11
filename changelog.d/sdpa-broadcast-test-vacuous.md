kind: the CUDA emitter spells `Qualified` operations; a flash SDPA test can now fail
---
`flash_sdpa_f16_full_mqa_broadcast_route_large_fa2` compared its output with an absolute floor of 0.094 while every
expected value was below 0.022 (computed on the host), so an all-zero output passed (ROADMAP SA-17). The test values
are now offset by 0.5, and the shared case asserts the reference is more than twice the floor. Test-only. Verified on
sm_89 (RTX 4070 Laptop, driver 621.47): `flash_sdpa_smoke` 7 of 7 pass; with the broadcast output zeroed, both
broadcast cases fail and the other 5 pass.

Further tests in 15 `baracuda-kernels` files passed on an all-zero output and no longer do (ROADMAP SA-17): bf16
loss tests (and one f16 MSE case) whose absolute bound was wider than the values; the f16 / bf16 flash SDPA forward
and backward cases and some FA2 f16 head-dim cases, for the same reason; and FA2 head-dim, softcap, ALiBi and
sliding-window cases that checked only that the output was finite. The compared cases now also require the total
error to be under half the reference's total magnitude; the finite-only cases require a non-zero output. Test-only.
Verified on sm_89 (driver 621.47): the 15 files pass, and with the outputs zeroed only the input-rejection tests pass.

Two more such tests in the `reduce_*` files are fixed: the bf16 population variance along axis 2 (every expected value
was below the tolerance floor) and a product-gradient axis case whose expected gradient was all zeros. Test-only.
Verified on sm_89 (driver 621.47): both files pass (28 of 28), and with the outputs zeroed only a refusal test passes.

All 8 ReGLU tests (forward and backward, 4 dtypes) fed an all-negative input, so every expected value was zero and the
positive branch of the kernel was never exercised. These inputs, and the same ones in the GLU, GeGLU and SwiGLU tests,
now take both signs. Test-only. Verified on sm_89
(driver 621.47): 8 of 8 ReGLU and 24 of 24 other gated tests pass; with the outputs zeroed all 8 ReGLU tests fail.

The `powi` backward and GELU-erf comparison tests now also fail if the kernel writes nothing (13 of 13 pass on sm_89).

More `baracuda-kernels` tests that could not fail are fixed, test-only: the direct-FFI GEMV and dense GEMM tests used
an all-zero `A` (the fill pattern is constant at modulus 7), which also left the initial `D` of the `beta` cases all
zero; the large-row and extra-dtype argsort tests accepted indices that are all 0 and now require a permutation;
instance-norm backward checked only finiteness; a bf16 Gumbel-softmax backward and a truncated batched SVD case
accepted zeros; and two cases whose expected result is 0 now start from a non-zero buffer. Verified on sm_89
(driver 621.47): the 9 files pass.

Three more, test-only: the Q4_0 MMVQ offset-plus-stride case had an expected value of exactly 0 (its activation ramp is
orthogonal to the weights), a bf16 softmax backward case had values under the tolerance floor, and the Bernoulli
`p = 0` case started from a zeroed output. Verified on sm_89 (driver 621.47): the 3 files pass (18 of 18).

`baracuda-cuda-emit` now lowers `ScalarExpr::Qualified` (rounding mode, flush-to-zero, approximate) at f32 / f32s,
and a rounding mode at f64, where it declined before (ROADMAP SA-46). A rounding mode is the intrinsic that carries it
(`__fadd_rd`, `__dsqrt_ru`, ...); `ftz` flushes each operand and the result; `approx` is the PTX fast instruction for
`Sqrt`, `Rsqrt`, `Recip`, `Exp2` and `Log2` and `__cosf` for `Cos`, while `Div` stays exact because `div.approx.f32` is
documented only for divisors up to 2^126. f16 / bf16 elementwise bodies take a rounding mode on `Add`, `Sub`, `Mul`,
`Div` and `Sqrt` (the `f32` intrinsic, then the conversion under the same mode); `ftz`, `approx` and `Fma` there
decline by name. Verified on sm_89 (RTX 4070 Laptop, driver
621.47): `typed_exprs` 10 of 10, directed rounding and flush-to-zero bit for bit against the Unpopped oracle, the
approximate forms inside `unpopped::numerics::approx_within`.
