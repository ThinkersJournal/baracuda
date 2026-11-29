kind: a context destroyed through `baracuda_driver::Context` gives its dense GEMM handle-pool slot back
---
The dense GEMM handle pool now gives a slot back when its context is dropped (the pool has 8 slots), so a process that creates and drops many contexts no longer falls onto the slow create/destroy path after the eighth. New read-only `baracuda_kernels::gemm::dense_gemm_pool_reclaimed()`. Contexts destroyed any other way keep their slot, as before.
