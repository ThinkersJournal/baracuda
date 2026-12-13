kind: **Added**: planar RGB decode output in `baracuda-nvimagecodec`
---
`baracuda-nvimagecodec`: `Image::new_planar_rgb8` decodes into three planes, R then G then B (ROADMAP SA-34).
Device-verified on sm_89 (RTX 4070 Laptop, driver 621.47), nvImageCodec 0.10.1, with PNG and JPEG input.
