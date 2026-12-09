kind: `f16` / `bf16` for the segment forward and backward plans
---
ROADMAP E3: `SegmentSumPlan`, `SegmentMeanPlan`, `SegmentMaxPlan`, `SegmentMinPlan` and `SegmentProdPlan` take `f16`
and `bf16`; half types accumulate in `f32`. New device test: `segment_sorted_half.rs`.
The five `UnsortedSegment*Plan`s take them too; they accumulate in an `f32` workspace (see `workspace_size()`),
and an empty max / min segment is -inf / +inf. New device test: `segment_unsorted_half.rs`.
The ten segment backward plans (sorted and unsorted sum, mean, max, min, prod) take them as well; mean and prod
compute in `f32` and round once. New device test: `segment_backward_half.rs`.
The device-test workflow sets `NVCC_APPEND_FLAGS` for now so nvcc builds on the runner.
Dependency: `serde` 1.0.230.
