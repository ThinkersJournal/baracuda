kind: feat
---
The kernel-layer CUDA lowering spells loads and stores through a cluster-shared pointer as `ld.shared::cluster` and `st.shared::cluster` (after `cvta.to.shared::cluster`) for 32-bit and 64-bit element types, and prints a packed value stored through such a pointer as one `.v2` or `.v4` store with an alignment trap; other lane counts are refused by name. NVIDIA only, sm_90 or newer. Printed text only: the forms were checked against the PTX manual's text and have not been assembled or run.

A second census, `baracuda-cuda-emit/tests/emit_census.rs`, takes the emitter's side: every unary and binary operator has a row saying whether the printed CUDA lifts back to the same tree (18 do), to an equivalent expansion pinned exactly (5), to text the parser does not read, or is declined. Tests only.
