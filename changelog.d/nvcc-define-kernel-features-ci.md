kind: CI: the kernel-features device workflow sets the nvcc host define
---
The feature-gated device-test workflow now sets `NVCC_APPEND_FLAGS=-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH`, as the main device-test workflow already does, so nvcc builds on the runner's newest MSVC toolset. A `CLAUDE.md` records the rule for lanes. Checked by reading both workflows and by running the E4M3 sort-key device test with the define on MSVC 14.52.
