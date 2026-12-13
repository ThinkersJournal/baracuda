kind: **BREAKING**: TensorRT `Layer` setters return `Result`, `PluginLibraryHandle` is no longer `Copy`; new builder layers
---
`baracuda-tensorrt-builder`: cumulative-sum, scatter and normalization layers (ROADMAP SA-33):
`Network::add_cumulative_sum`, `add_scatter` (with `ScatterMode`) and `add_normalization`; the `baracuda-tensorrt-sys`
shim gains the matching three functions.
Device-verified on sm_89 (RTX 4070 Laptop, driver 621.47), TensorRT 10.16.1.11: `cargo gpu-test -p
baracuda-tensorrt-builder --features shim,device-tests --test builder_smoke`, 21 passed, 0 failed. Not covered:
`ScatterMode::Element`; the pre-10.15 `addNormalization` fallback was not compiled.

`baracuda-tensorrt-builder`: the 16 `Layer::set_*` methods now return `Result<()>` and fail with `Error::Call` when the
layer is of another kind. Before, safe code could call, for example, `set_conv_stride` on a concatenation layer, which
downcast the C++ object to the wrong class (undefined behaviour). `baracuda-tensorrt-sys` gains `trtLayerGetType`.

`baracuda-tensorrt-builder`: a tensor from another network, or a network, config or profile from another builder, is now
refused with `Error::Call`; the lifetimes allowed the mix and TensorRT was handed the foreign pointer.

`baracuda-tensorrt`: two ways safe code could break memory safety are closed. A `Dims` literal with `rank > 8` could
hand TensorRT an `nb_dims` past its array; `rank` is now clamped. `PluginLibraryHandle` was `Copy`, so a library could
be deregistered twice; it is now moved into `deregister_library`.
