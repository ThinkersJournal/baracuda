kind: baracuda-forge: the object cache records the toolchain it was built with
---
The forge's incremental object cache now includes the `nvcc --version` output, `CUDA_PATH` and `NVCC_APPEND_FLAGS` in its key, and the build scripts rerun when `CUDA_PATH` or `NVCC_APPEND_FLAGS` changes. An object compiled under one toolchain is recompiled under another. New tests cover each of the three fields at the hash and at `needs_rebuild`, with a same-toolchain control that still reuses the object.
