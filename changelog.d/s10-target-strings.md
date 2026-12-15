kind: fix: the tcgen05 and scatter requirement strings name sm_100a alone
---
The `#error` text and `KernelInterface` requirement for `tcgen05` and `tile::scatter4` in `baracuda-cuda-emit` now say `sm_100a`, not "sm_100a or newer": an `a` target's features are not inherited by later targets.
