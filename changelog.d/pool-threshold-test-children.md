kind: test: the dense GEMM pool-threshold device test runs its own n = 7, 8, 9 cases
---
`gemm_dense_pool_threshold` now runs each prior-context count (7, 8, 9) in its own child process when `BARACUDA_PRIOR_CTX` is unset, so the device-test job runs it without an environment variable. Setting the variable still runs a single count in-process. Test-only.
