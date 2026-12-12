kind: tests outside baracuda-kernels that an unwritten output could pass now fail it
---
Test-only (SA-17). The `cufft` strided-versus-contiguous comparison, 12 `ozimmu` tests, the `smemrow` variant gate in
`kernels-bench` and the E4M3 saturation test in `transformer-engine` now fail on an all-zero output. `runtime`'s
`stream_write_value_32` passed silently when the export was missing; that is now a declared skip. Verified on sm_89
(driver 621.47): the changed test binaries pass as written; with their downloads zeroed each strengthened test fails.
Also re-checks the `OP-MATRIX.md` Notes that name op kinds, modes or limits against source (SA-37) and fixes two stale doc comments (FlashAttention-2 head dims, `BinaryBackwardPlan` kinds); no behaviour change.
