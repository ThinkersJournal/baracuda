kind: tests that an unwritten output could pass now fail it
---
Test-only (SA-17). In `baracuda-kernels`, the CTC backward invariant tests, the fully-masked-row audit and two fused
linear cross-entropy tests now require a non-zero result: each passed on an all-zero output. Verified on sm_89
(driver 621.47): the four files pass as written and fail with their downloads zeroed (one host-only test excepted).
- `cusolver_ffi_smoke`: the 13 tests checked only status and `info`. Each now also checks the defining identity of its result (`A = U S V^T`, `A x = b`, and so on). Verified on sm_89, driver 621.47: 13 pass, and all 13 fail when the downloaded results are scaled by 1.001.
