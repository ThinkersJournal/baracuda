kind: `run_checked` on the gather and index_select backward plans; gpu-run holder visible across accounts; device CI reports a risen skip count
---
ROADMAP E4b, backward half: `GatherBackwardPlan` and `IndexSelectBackwardPlan` gain `run_checked`, which takes a device `u32` that the kernel adds one to for every cell it skips because its index is out of range; read it with `IndexBoundsPlan::check`. New `baracuda_kernels_{gather,index_select}_backward_*_checked_run` symbols (16); the existing symbols and `run` behave as before.

`scripts/gpu-run.ps1` (v5) keeps its holder lockfile and `gpu-run.log` in `%ProgramData%\gpu-run`, opened to
Authenticated Users, instead of the per-account `%TEMP%`, so a waiting CI step can name the lane that holds the lock
(ROADMAP S20). If that directory cannot be written, it says so and falls back to `%TEMP%`. The mutex name and
`gpu-run-mutex.ps1` are unchanged. Single-account tested.

The "skips ROSE" flag (ROADMAP S21) never fired in CI: nothing set `BARACUDA_PREVIOUS_RESULTS`. `xtask test-gpu` now takes `BARACUDA_PREVIOUS_RESULTS_DIR` (replacing it), compares each results file with the last passing record of the same name and then keeps the new one; `device-tests.yml` sets it for runs of main. A failed run does not replace the baseline. Test: `the_baseline_survives_a_failed_run_and_flags_the_next_rise`. The proposed job split is declined (one runner). The workflow step is not verified until a device run of main has executed it twice.

`Cargo.lock` takes `serde_json` 1.0.157 (RUSTSEC-2026-0649 and -0650).
