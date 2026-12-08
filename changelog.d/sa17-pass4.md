kind: docs and tests: stale device-test guidance corrected; Mamba block tests no longer pass on an all-zero SSM output
---
`CONTRIBUTING.md` told contributors to `#[ignore]` GPU tests and `docs/DEVICE-TESTS.md` said the device lane was not running; both corrected. ROADMAP E0b and SA-38 are marked done. `mamba1_block_smoke` and `mamba2_block_smoke` assert the SSM output itself is non-zero, not only the residual sum (ROADMAP SA-17 pass 4).

Also: a device test pins logsumexp and max/min backward on infinite and NaN rows (ROADMAP E0d), run on the RTX 4070 (driver 621.47), 4 passed. The Mamba block tests ran on the same driver, 2 passed. No library behaviour change.
