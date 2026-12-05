kind: device tests of `baracuda-runtime` refuse to run outside `gpu-run`
---
ROADMAP S19: new `baracuda-cuda-sys` feature `gpu-run-guard`, turned on by `baracuda-runtime/device-tests`, makes the Runtime loader panic unless `GPU_RUN_HELD=1` (set by `gpu-run`) or `BARACUDA_ALLOW_UNGATED_GPU=1`. Builds without that feature are unchanged.
