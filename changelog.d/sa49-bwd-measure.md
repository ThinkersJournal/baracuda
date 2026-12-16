kind: **Added**: conv2d backward algorithm measurement (SA-49), test and results
---
`baracuda-kernels`: `tests/conv2d_bwd_measure.rs` (features `cudnn`, `device-tests`) times every cuDNN backward-data and backward-filter algorithm 0..5 against the pinned `ALGO_1` over 10 shapes in f32 and f16, and asserts agreement with it. Results from one run on an RTX 4070 Laptop (sm_89, driver 621.47) are in `docs/conv2d-picker-measurements.md`: `ALGO_1` is not the fastest on most shapes. No default changes.
Also: `tools/check-helper-instantiation.py` finds Visual Studio when vswhere reports the install as incomplete (`-latest` printed nothing there, the script then called a relative `vcvars64.bat` path and exited 1); it falls back to `-all` and names the failure.
