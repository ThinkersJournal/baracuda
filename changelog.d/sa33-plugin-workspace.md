kind: feat: Rust TensorRT plugins can ask for scratch (workspace) memory
---
`baracuda-tensorrt`: `CustomPlugin::workspace_bytes` (asked at build time with each tensor's largest shape; default none) and `CustomPlugin::enqueue_with_workspace` (default calls `enqueue`, so existing plugins are unchanged). `baracuda-tensorrt-sys`: the plugin vtable gains `workspace_size` and `enqueue` takes the workspace pointer (shim `getWorkspaceSize`). Test: `a_rust_plugin_gets_the_workspace_it_asked_for` (copies through the workspace; fails on a null buffer). SA-33.
