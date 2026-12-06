kind: `IndexSelectPlan::run_checked` counts skipped out-of-range cells
---
First slice of ROADMAP E4b: `IndexSelectPlan::run_checked` takes a device `u32` that the kernel adds one to for every
output cell it skips because the index is out of range; read it with `IndexBoundsPlan::check`. New
`baracuda_kernels_index_select_*_checked_run` symbols; the existing symbols and `run` behave as before. The other
indexing families still skip silently.
