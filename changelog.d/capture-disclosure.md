kind: Docs: which earlier versions are affected by handle creation inside a stream capture
---
**Affected earlier versions.** In published `baracuda-kernels-sys` versions, a cuBLAS (dense GEMM), cuDNN (convolution, pooling), cuSOLVER, cuRAND or cuFFT facade call made inside `Stream::capture` that had to create a handle or plan ends the process with an access violation (`0xC0000005`) instead of returning an error. All 24 versions that were not yanked when measured, `0.1.0-alpha.80` through `0.1.0-alpha.242`, are affected (RTX 4070, Windows driver 32.0.16.2140). Earlier versions were already yanked and were not measured. The same calls made outside a capture, and dense GEMM inside a capture with a handle already pooled, returned success.

Fixed in stages: dense GEMM is refused with a typed error from `0.1.0-alpha.245`; the cuDNN, cuSOLVER, cuRAND and cuFFT facades from `0.1.0-alpha.246`; the `baracuda-kernels` plans from `0.1.0-alpha.247`. The affected-version measurement covered the facades, not the plans. Handle creation anywhere else is not covered. Limit: the cuSOLVER `*_workspace_size` functions take no stream and check only the default stream, so call them before the capture.

Use `0.1.0-alpha.247` or later, and create handles and plans before beginning a capture. No version is yanked for this: the affected versions work outside a capture.
