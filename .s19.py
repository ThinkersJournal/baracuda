p='ROADMAP.md'
lines=open(p,'rb').read().decode().split('\n')
i=[n for n,l in enumerate(lines) if l.startswith('| S19 ')]
assert len(i)==1
l=lines[i[0]]; a='Done when: the runtime loader has the same guard'
assert l.count(a)==1
lines[i[0]]=l.replace(a,'**RUNTIME LOADER CLOSED 2026-12-05:** `baracuda-runtime/device-tests` turns on `baracuda-cuda-sys/gpu-run-guard`, which panics in `runtime()` outside `gpu-run`; `tests/gpu_run_guard.rs` (the refusal goes red with the guard call removed; under `cargo gpu-test` on the RTX 4070 the crate ran 56 passed, 0 failed, 1 declared skip). Other crates that load a CUDA library with no driver context were not surveyed. '+a)
open(p,'wb').write('\n'.join(lines).encode())
