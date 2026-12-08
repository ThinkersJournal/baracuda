kind: `f16` / `bf16` for the embedding backward plans
---
ROADMAP E3: `EmbeddingBackwardPlan`, `EmbeddingBagBackwardPlan` and `EmbeddingBagMaxBackwardPlan` take `f16` and `bf16`
(32-bit CAS atomic add; `i32` and `i64` indices where the plan is generic over them). New device tests:
`embedding_backward_half.rs`, and `adaptive_pool_half.rs` (the adaptive pools already took both types).
ROADMAP status: S18, S2, E4 and E4b marked done, S20 marked built with its done-when still unobserved.
