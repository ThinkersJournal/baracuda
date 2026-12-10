kind: docs: `OP-MATRIX.md` dtype cells corrected (SA-37)
---
The indexing, segment, image, msort and unique rows listed fewer dtypes than the plans accept (mostly missing `f16`/`bf16`), `UniquePlan` was still described as declining, and the pad, SDPA-backward and CTC notes described limits that no longer exist. Verified by reading the dtype checks in the source at `a1d0a653` (image rows at `f7fdc537`); nothing was built or run.
Also adds ROADMAP row E4c (the out-of-range index error does not name the first bad position).
Merges the two `AffinePlan` rows into one: there is one rank-1 plan (contiguous or strided), and it does not accept `u8`.
