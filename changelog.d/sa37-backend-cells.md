kind: docs: OP-MATRIX Backend cells corrected (SA-37)
---
`OP-MATRIX.md` listed `BatchedQrPlan`, `BatchedQrMaterializePlan`, `BatchedOrmqrPlan` and `BatchedOrmqrWyPlan` as cuSOLVER. By their sources they are cuBLAS, bespoke, bespoke, and bespoke plus cuBLAS. Checked by reading the code at `26e19d03`; nothing was run on a device. The two batched QR rows now also state the `m ≥ n` requirement.
