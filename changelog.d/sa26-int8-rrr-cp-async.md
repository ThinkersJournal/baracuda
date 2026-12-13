kind: performance
---
The int8 RRR GEMM kernels (`s8` and `u8`, with and without bias) load their K-tiles with `cp.async` and fetch the next
one while multiplying the current one (SA-26). Unaligned or partial tiles are copied as before.
On an RTX 4070 Laptop (sm_89), not a quiet machine, `gemm_s8_rrr_sm80` ran 4.7x to 5.2x faster on three aligned shapes,
2.05x at m=1 and about the same (1.01x) with misaligned operands.

The CUTLASS NOTICE files and the vendored FlashInfer `VENDOR.md` were brought up to date (SA-36).
