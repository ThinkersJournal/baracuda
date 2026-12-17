kind: fix(kernels-sys): E4M3 sort key host path
---
The host fallback of the E4M3 sort key now decodes subnormals correctly. A new device-runner test compares the host path with the device path for all 256 bit patterns and all 65536 pairs.
