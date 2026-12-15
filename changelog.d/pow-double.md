kind: feat: the CUDA frontend lifts C `pow` (double) to `BinaryOp::Pow`
---
`baracuda-cuda-parse`: `CUDA` now carries its own binary math table (`cuda_binary_fn`): Unpopped's defaults plus `pow`, so a kernel calling `pow(double, double)` (the U19 census wall, `acc_pow(double, double)`) lifts instead of declining. `__powf` stays a decline (fast-math). Test: `cuda_pow_and_powf_lift_to_pow_and_fast_powf_refuses`.
