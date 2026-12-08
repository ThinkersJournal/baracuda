kind: `f16` / `bf16` for the sorted segment plans
---
ROADMAP E3: `SegmentSumPlan`, `SegmentMeanPlan`, `SegmentMaxPlan`, `SegmentMinPlan` and `SegmentProdPlan` take `f16`
and `bf16`; half types accumulate in `f32`. New device test: `segment_sorted_half.rs`.
