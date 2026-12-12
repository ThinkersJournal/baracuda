kind: tests that an unwritten output could pass now fail it
---
Test-only (SA-17). In `baracuda-kernels`, the CTC backward invariant tests, the fully-masked-row audit and two fused
linear cross-entropy tests now require a non-zero result: each passed on an all-zero output. Verified on sm_89
(driver 621.47): the four files pass as written and fail with their downloads zeroed (one host-only test excepted).
