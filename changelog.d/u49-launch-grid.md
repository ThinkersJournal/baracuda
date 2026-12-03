kind: **BREAKING**: takes unpopped ~0.67, fireline ~0.15, fishstringer ~0.17; emit/parse/seam 0.67.0; the CUDA backend lowers `Stmt::LaunchGrid`
---
`Cuda::lower_launch_module` lowers a module's entry kernel with every grid it launches by `Stmt::LaunchGrid` (CUDA dynamic
parallelism, ROADMAP U49, board 539): one `__global__` per launched function and block shape, the child's argument block built from the
parent's. A zero grid extent or a rejected launch traps. The interface states that the source needs relocatable device code linked with
`cudadevrt`. A launched function with a `max_depth` is declined by name. **Patent note:** this is for CUDA on NVIDIA only; implementing the
statement for a non-CUDA target would likely violate US 12,650,881 or US 12,801,436 (not a clearance, not legal advice). Verified: the
emitted sources of the published fixture and of a three-level module compile and device-link with nvcc 13.3 for sm_89; not run on a device.
A `ProxyFence` over `Global`, which the checker admits since unpopped 0.66.10, is declined by name.
