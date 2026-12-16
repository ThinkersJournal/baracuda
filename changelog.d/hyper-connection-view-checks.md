kind: fix(kernels): the hyper-connection plans require row-major contiguous views
---
`HyperConnectionPlan::can_implement` and `run_backward`, and `HyperConnectionDynamicPlan::can_implement`, require each tensor view to be row-major contiguous (an axis of extent 1 may carry any stride) and its backing slice to hold the whole extent. New `view_check::check_dense_contiguous` and `baracuda_kernels_types::is_row_major`, with host tests for `is_row_major` and stand-in-view tests of the check that run with the device tests.
