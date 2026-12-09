kind: xtask test-gpu names the baseline it compared
---
`xtask test-gpu` now prints the baseline file and commit it compared skip counts against, or that no baseline was found, so a quiet log no longer looks like a comparison that ran (S21). Verified: `cargo test -p xtask baseline` (1 passed).
