kind: stronger tests, and the unconsumed kernel helper headers are now compiled
---
Test-only (SA-17). The `cufft` strided-versus-contiguous comparison, 12 `ozimmu` tests, the `smemrow` variant gate in
`kernels-bench` and the E4M3 saturation test in `transformer-engine` now fail on an all-zero output. `runtime`'s
`stream_write_value_32` passed silently when the export was missing; that is now a declared skip. Verified on sm_89
(driver 621.47): the changed test binaries pass as written; with their downloads zeroed each strengthened test fails.
Also re-checks the `OP-MATRIX.md` Notes that name op kinds, modes or limits against source (SA-37) and fixes two stale doc comments (FlashAttention-2 head dims, `BinaryBackwardPlan` kinds); no behaviour change.
Also (SA-29) instantiates the seven kernel helper headers that no kernel includes and compiles them for sm_80 and
sm_89 (`tools/check-helper-instantiation.py`, run by the self-hosted device workflow; compile only). Fixed:
`smem_budget_for_arch` returned more SMEM than a block can have on sm_86 (148 KB against 99 KB) and sm_120 / sm_121
(212 KB against 99 KB); no shipped kernel calls it. Header notes now say that the `baracuda::hmath` transcendentals must
be called qualified and that `block_scan_exclusive_sum_*` is subject to floating-point rounding.
