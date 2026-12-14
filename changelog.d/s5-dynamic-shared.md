kind: additive: the CUDA emitter lowers launch-sized shared memory
---
`baracuda-cuda-emit` lowers a `Shared` allocation with `Extent::Param` to `extern __shared__` (ROADMAP S5, first slice): one per kernel, bounds-checked against its parameter; the launcher passes `count * element size` as the dynamic shared bytes, and `KernelInterface::dynamic_shared` names the parameter. A second one, one in a launched function and a tensor-map access to one are refused by name. Run on an sm_89 GPU against the interpreter.
