kind: `f16` / `bf16` for grid sample, affine grid, RoI align / pool and NMS
---
ROADMAP E3: `GridSamplePlan`, `GridSampleBackwardPlan`, `AffineGridPlan`, `RoiAlignPlan`, `RoiAlignBackwardPlan`,
`RoiPoolPlan`, `RoiPoolBackwardPlan` and `NmsPlan` take `f16` and `bf16`; half types compute in `f32`.
The four RoI plans refuse a half-precision batch above 256 (`bf16`) or 2048 (`f16`), because `batch_idx` is stored
in `rois` in the value dtype. New device test: `image_half.rs`.
