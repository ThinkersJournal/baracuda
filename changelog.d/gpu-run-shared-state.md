kind: gpu-run holder visible across accounts
---
`scripts/gpu-run.ps1` (v5) keeps its holder lockfile and `gpu-run.log` in `%ProgramData%\gpu-run`, opened to
Authenticated Users, instead of the per-account `%TEMP%`, so a waiting CI step can name the lane that holds the lock
(ROADMAP S20). If that directory cannot be written, it says so and falls back to `%TEMP%`. The mutex name and
`gpu-run-mutex.ps1` are unchanged. Single-account tested.
