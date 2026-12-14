kind: indexed BF16 matrix-vector multiply (`GgufMmvqIndexedPlan`)
---
`GgufMmvqIndexedPlan` computes `output[r, i] = sum_k weights[ids[r], i, k] * activations[r, k]` on the GPU: every input row
picks its own weight from a BF16 stack `[n_stack, n_rows, n_cols]`, with f32 activations and output (ROADMAP S22). Rows
whose id is not below `n_stack` are written as NaN. The raw launcher is `baracuda_kernels_mmvq_indexed_bf16_f32_run`
(an ABI addition; `ABI_VERSION` is unchanged). Device tests in `tests/mmvq_indexed_smoke.rs` compare bit for bit with a
host model, including more rows than one grid dimension holds.
