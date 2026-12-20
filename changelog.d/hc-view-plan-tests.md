kind: test: hyper-connection plans refuse non-contiguous views
---
New `crates/baracuda-kernels/tests/hyper_connection_views.rs` (features `mhc`, `device-tests`) builds `HyperConnectionPlan`, `HyperConnectionDynamicPlan` and the backward path and feeds them tensor views that are not row-major contiguous: a broadcast (stride 0) input, gradient and projection, a strided output and a strided weight. Each is refused with an error, and the contiguous controls are accepted. 8 passed on the device (RTX 4070, sm_89) via `scripts/gpu-run.ps1`.
