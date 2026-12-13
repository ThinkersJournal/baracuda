kind: **Fixed**: `HyperConnectionPlan` results for more than 16 streams
---
`baracuda-kernels`: `HyperConnectionPlan` returned wrong output, and wrong `x_expanded` and `h_res` gradients, with no error, for `n_streams` from 17 to 31 (all element types). Recompute any results obtained at those sizes. The fix is in the vendored mHC kernels (`vendor/mhc/VENDOR.md`). Forward and backward are verified against an `f64` reference and central differences at `n` = 1, 2, 3, 8, 16, 17 and 31 on sm_89 (RTX 4070 Laptop, driver 621.47) (ROADMAP SA-31).
