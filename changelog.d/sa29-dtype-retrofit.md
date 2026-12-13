kind: internal cleanup, no behaviour change
---
The norm, softmax, loss, attention, SDPA, FlashAttention, sparse 2:4 GEMM, causal conv1d, selective-scan and SSD kernels
now take their half / bf16 load and store helpers from `baracuda_dtype_promote.cuh` instead of local copies (SA-29).
The PTX of every kernel file that includes a changed file is identical before and after (sm_89, CUDA 13.3).

Also adds the first noisy kernel performance report, `bench-reports/dev-laptop-4070/` (SA-24), and a second one taken with no compiler running. The second does not meet the guide's quiet conditions
(Balanced power plan, desktop apps open).
