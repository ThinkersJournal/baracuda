kind: **Added**: planar RGB decode output; TensorRT one-hot, reverse-sequence, grid-sample, non-zero and NMS layers; data-dependent TensorRT outputs; TensorRT plugins written in Rust; unconsumed kernel helpers checked on the GPU, `SmemTile2D` alignment fault fixed
---
`baracuda-nvimagecodec`: `Image::new_planar_rgb8` decodes into three planes, R then G then B (ROADMAP SA-34).
Device-verified on sm_89 (RTX 4070 Laptop, driver 621.47), nvImageCodec 0.10.1, with PNG and JPEG input.

`baracuda-tensorrt-builder`: `add_one_hot`, `add_reverse_sequence`, `add_grid_sample` and the `SampleMode` enum (ROADMAP SA-33).
Device-verified on sm_89 (RTX 4070 Laptop, driver 621.47), TensorRT 10.16.1.11.

`baracuda-tensorrt`: `ExecutionContext::set_bounded_output` and `bounded_output_shape` run outputs whose size depends on the data: the caller's buffer, and the shape TensorRT reports. TensorRT asks for more than the result needs (512 bytes for 24 on 10.16), and an enqueue that asks for more than the buffer holds fails.
`baracuda-tensorrt-builder`: `add_non_zero`, `add_nms` and `BoxFormat`. Same device; `builder_smoke` 29 of 29.
`baracuda-tensorrt`: `CustomPlugin` and `register_plugin` write a TensorRT (`IPluginV3`) layer in Rust, `Float` tensors only; `baracuda-tensorrt-builder`: `Network::add_plugin`. Verified on the same device by a plugin rebuilt from a serialized engine (`builder_smoke` 30 of 30).
`baracuda-kernels-sys`: `tile_load_row_major` and `tile_store_row_major` (`baracuda_smem_tile.cuh`) faulted with "misaligned address" when the global base pointer was not 16-byte aligned; they now take the scalar path there. No shipped kernel includes the header. The other unconsumed kernel helpers were run on sm_89 against host results and agree (ROADMAP SA-29).
`baracuda-cuda-emit`: the `cp.async` lowering has a device test (every width, `.cg`, L2 prefetch, `src-size` zero fill); it, the sparse `mma.sp` and the `mbarrier` device tests pass on sm_89, driver 621.47 (ROADMAP SA-52).
