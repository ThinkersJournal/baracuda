kind: f16/bf16 for the sort family
---
`SortPlan`, `ArgsortPlan`, `MsortPlan`, `TopkPlan`, `KthvaluePlan`, their backward plans, `SearchsortedPlan`,
`UniqueConsecutivePlan` and `UniquePlan` take `f16` and `bf16` (ROADMAP E2). Half values order as their exact `f32`
widening: NaN is the largest value, `-0` equals `+0`, ties keep ascending index, subnormals are not flushed, and
outputs keep the input bits. Half `ArgsortPlan` declines `row_len > 1024` (there is no half radix kernel).
Device test: `tests/sort_family_half.rs`.
