# baracuda: lane instructions

- nvcc needs `-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH` (`NVCC_APPEND_FLAGS` works; `tools/build-slot.py` sets it). Set it in any build script, CI job or self-hosted-runner env that calls nvcc outside a build slot.
