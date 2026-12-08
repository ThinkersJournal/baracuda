kind: `f16` / `bf16` for the segment forward plans
---
ROADMAP E3: `SegmentSumPlan`, `SegmentMeanPlan`, `SegmentMaxPlan`, `SegmentMinPlan` and `SegmentProdPlan` take `f16`
and `bf16`; half types accumulate in `f32`. New device test: `segment_sorted_half.rs`.
The five `UnsortedSegment*Plan`s take them too; they accumulate in an `f32` workspace (see `workspace_size()`),
and an empty max / min segment is -inf / +inf. New device test: `segment_unsorted_half.rs`.
