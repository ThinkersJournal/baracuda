kind: the large MQA-broadcast flash SDPA test can now fail
---
`flash_sdpa_f16_full_mqa_broadcast_route_large_fa2` compared its output with an absolute floor of 0.094 while every
expected value was below 0.022 (computed on the host), so an all-zero output passed (ROADMAP SA-17). The test values
are now offset by 0.5, and the shared case asserts the reference is more than twice the floor. Test-only. Verified on
sm_89 (RTX 4070 Laptop, driver 621.47): `flash_sdpa_smoke` 7 of 7 pass; with the broadcast output zeroed, both
broadcast cases fail and the other 5 pass.
