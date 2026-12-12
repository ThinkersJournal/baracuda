kind: test: cuSOLVER FFI smoke tests check results
---
- `cusolver_ffi_smoke`: the 13 tests checked only status and `info`. Each now also checks the defining identity of its result (`A = U S V^T`, `A x = b`, and so on). Verified on sm_89, driver 621.47: 13 pass, and all 13 fail when the downloaded results are scaled by 1.001.
