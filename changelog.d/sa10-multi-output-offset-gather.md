kind: feat
---
A multi-output elementwise op can now carry a runtime base offset (the input pointers and every output pointer are shifted at kernel entry) or a gather (the index is resolved once and every output reads the same gathered address, with the op's out-of-range policy applied to each output). Device tests cover both, including Skip, ZeroFill and Clamp. A multi-output op that combines an offset with a gather or scatter, or that scatters, is still refused by name.
