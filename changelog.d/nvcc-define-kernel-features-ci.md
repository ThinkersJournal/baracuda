kind: CI: the kernel-features device workflow sets the nvcc host-compiler define
---
The feature-gated device-test workflow now sets `NVCC_APPEND_FLAGS=-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH`, as the main device-test workflow already does. A `CLAUDE.md` records the rule for lanes. Checked by running the E4M3 sort-key device test, which compiles with nvcc, with the define set.
