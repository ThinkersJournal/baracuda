kind: features
---
`baracuda-tensorrt-builder`: cumulative-sum, scatter and normalization layers (ROADMAP SA-33):
`Network::add_cumulative_sum`, `add_scatter` (with `ScatterMode`) and `add_normalization`; the `baracuda-tensorrt-sys`
shim gains the matching three functions.
Device-verified on sm_89 (RTX 4070 Laptop, driver 621.47), TensorRT 10.16.1.11: `cargo gpu-test -p
baracuda-tensorrt-builder --features shim,device-tests --test builder_smoke`, 21 passed, 0 failed. Not covered:
`ScatterMode::Element`; the pre-10.15 `addNormalization` fallback was not compiled.
