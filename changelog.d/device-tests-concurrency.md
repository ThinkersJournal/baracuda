kind: CI: the device-test workflow keeps one waiting run
---
Pushes to `main` and the nightly device run now share one concurrency group, so at most one waits behind the running one and a newer one replaces it; a running one is never cancelled. A manual dispatch is not replaced. The waiting run tests the newest `main`; merges it replaced are not tested on their own.
