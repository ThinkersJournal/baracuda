kind: **BREAKING**: `baracuda-seam` takes `fireline-announce` 0.28
---
`baracuda-seam` now depends on `fireline-announce` `~0.28.0`. In that release `SeamHello::advertise` returns a `Result` (`TooManyProfiles`, `NotAscending`); `baracuda_hello()` builds its one-entry hello with the infallible `profile_v1`, so its signature and the `baracuda_seam_hello` C entry point are unchanged. A new test pins `baracuda_hello()` to `advertise(&[BARACUDA_PROFILE], ..)`, and the two existing tests that call `advertise` unwrap the result. Verified with the `baracuda-seam` host tests.
