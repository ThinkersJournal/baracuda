kind: f16 / bf16 `Sum`, `Mean` and `Norm2` reductions accumulate in f32
---
`ReducePlan` `Sum`, `Mean` and `Norm2` kept the running total of an f16 / bf16 reduction in the element type (ROADMAP E0d). On
the device (RTX 4070 Laptop, driver 621.47) an f16 `Mean` or `Norm2` of 300s returned `inf`, and where one thread folds the whole
row (a non-contiguous reduce axis) a bf16 `Sum` of 4992 ones returned 256. The accumulator is now f32, narrowed once at the end,
so numerics change for these dtypes. NaN and +-inf inputs already behaved as IEEE. f32 and f64 are unchanged.
Test: `reduce_mean_norm2_var_nan.rs`, which failed on f16 and bf16 before the fix.
