kind: ci: the device run builds the kernels once
---
`device-tests.yml`: the `baracuda-kernels`, marlin + awq, `baracuda-flashinfer` and `baracuda-kernels-bench` steps are one
`cargo gpu-test` with the union of their features, so nvcc builds `baracuda-kernels-sys` once instead of four times. The
sm89 and flashinfer test files of `baracuda-kernels` now run there too. One results file,
`device-test-results-kernels.json`, replaces four. Compile-checked without CUDA; the run itself is verified by the first
device run after merge.
