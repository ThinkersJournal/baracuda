kind: facade capture refusal: late-capture status and message text
---
The cuDNN, cuSOLVER, cuRAND and cuFFT facades now return status 3 rather than 5 when a handle or plan creation fails and the stream has begun capturing since the first query. The `Error::from_kernel_status(3)` message no longer carries a run of literal spaces.
