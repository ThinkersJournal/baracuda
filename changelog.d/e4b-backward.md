kind: `run_checked` on the gather and index_select backward plans counts skipped out-of-range cells
---
ROADMAP E4b, backward half: `GatherBackwardPlan` and `IndexSelectBackwardPlan` gain `run_checked`, which takes a device `u32` that the kernel adds one to for every cell it skips because its index is out of range; read it with `IndexBoundsPlan::check`. New `baracuda_kernels_{gather,index_select}_backward_*_checked_run` symbols (16); the existing symbols and `run` behave as before.
