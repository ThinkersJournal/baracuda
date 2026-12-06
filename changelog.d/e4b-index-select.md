kind: `run_checked` on the index_select, gather, scatter_add, scatter and index_add plans counts skipped out-of-range cells
---
ROADMAP E4b, slices 1-3: `IndexSelectPlan`, `GatherPlan`, `ScatterAddPlan`, `ScatterPlan` and `IndexAddPlan` gain `run_checked`, which takes a device `u32` that the kernel adds one to for every
cell it skips because its index is out of range; read it with `IndexBoundsPlan::check`. New
`baracuda_kernels_{index_select,gather,scatter_add,scatter,index_add}_*_checked_run` symbols; the existing symbols and `run` behave as before. The backward plans (gather, index_select) still skip silently.
