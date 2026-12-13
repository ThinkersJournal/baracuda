kind: **Added**: planar RGB decode output; TensorRT one-hot, reverse-sequence and grid-sample layers
---
`baracuda-nvimagecodec`: `Image::new_planar_rgb8` decodes into three planes, R then G then B (ROADMAP SA-34).
Device-verified on sm_89 (RTX 4070 Laptop, driver 621.47), nvImageCodec 0.10.1, with PNG and JPEG input.

`baracuda-tensorrt-builder`: `add_one_hot`, `add_reverse_sequence`, `add_grid_sample` and the `SampleMode` enum (ROADMAP SA-33).
Device-verified on sm_89 (RTX 4070 Laptop, driver 621.47), TensorRT 10.16.1.11.
