kind: `IndexSelectPlan::run_checked` and `GatherPlan::run_checked` count skipped out-of-range cells
---
ROADMAP E4b, slices 1-2: `IndexSelectPlan::run_checked` and `GatherPlan::run_checked` take a device `u32` that the kernel adds one to for every
output cell it skips because the index is out of range; read it with `IndexBoundsPlan::check`. New
`baracuda_kernels_index_select_*_checked_run` and `baracuda_kernels_gather_*_checked_run` symbols; the existing symbols and `run` behave as before. The other
indexing families (scatter, scatter_add, index_add, backwards) still skip silently.
