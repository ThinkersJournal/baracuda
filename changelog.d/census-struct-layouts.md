kind: docs: compiled-harness struct layouts for the Unpopped census
---
Adds `docs/census-layouts/` with a harness that prints `sizeof`, `alignof` and `offsetof` for `Complex32`, `Complex64`, `Blob1` to `Blob16` and `Fp8E4M3Sort` as nvcc 13.5.79 lays them out, plus its raw output and a table. Verified by running the harness; its control struct printed the predicted layout.
