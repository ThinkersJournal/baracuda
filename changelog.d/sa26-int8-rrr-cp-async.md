kind: performance and features
---
The int8 RRR GEMM kernels (`s8` and `u8`, with and without bias) load their K-tiles with `cp.async` and fetch the next
one while multiplying the current one (SA-26). Unaligned or partial tiles are copied as before.
On an RTX 4070 Laptop (sm_89), not a quiet machine, `gemm_s8_rrr_sm80` ran 4.7x to 5.2x faster on three aligned shapes,
2.05x at m=1 and about the same (1.01x) with misaligned operands.

The CUTLASS NOTICE files and the vendored FlashInfer `VENDOR.md` were brought up to date (SA-36).

`baracuda-tensorrt-builder`: top-k layer (ROADMAP SA-33). `Network::add_top_k(input, TopKOp, k, axes)`; the
`baracuda-tensorrt-sys` shim gains `trtNetworkAddTopK`.
Device-verified on sm_89 (RTX 4070 Laptop, driver 621.47), TensorRT 10.16.1.11: `cargo gpu-test -p
baracuda-tensorrt-builder --features shim,device-tests --test builder_smoke`, 18 passed, 0 failed. Not covered: dynamic k,
`Int64` positions.

Docs, comments and emitted kernel notes were tidied: notes now state only which targets a statement is lowered for.

cuRAND generator creation now takes the same process-wide lock as cuBLAS and cuSOLVER handle creation: calls made at
the same time on different threads could fail with status 5.
