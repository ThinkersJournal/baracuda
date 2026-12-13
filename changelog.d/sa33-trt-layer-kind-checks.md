kind: breaking
---
`baracuda-tensorrt-builder`: the 16 `Layer::set_*` methods now return `Result<()>` and fail with `Error::Call` when the
layer is of another kind. Before, safe code could call, for example, `set_conv_stride` on a concatenation layer, which
downcast the C++ object to the wrong class (undefined behaviour). `baracuda-tensorrt-sys` gains `trtLayerGetType`.
