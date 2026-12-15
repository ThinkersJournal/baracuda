kind: feat: Rust TensorRT plugins can take and return element types other than `Float`
---
`baracuda-tensorrt`: `CustomPlugin::output_type` and `CustomPlugin::supports_types` (defaults keep `Float` only, so existing plugins are unchanged), and `PluginTensor::dtype`. `baracuda-tensorrt-sys`: the plugin vtable gains `output_type` and `supports_types`, `trtPluginTensor_t` gains `dtype`. Test: `a_rust_plugin_can_change_the_element_type_and_back` (two plugins reinterpret `Float` as `Int32` and back, device-verified). SA-33.
