# baracuda: lane instructions

- nvcc needs `-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH` (`NVCC_APPEND_FLAGS` works; `tools/build-slot.py` sets it). Without it cudafe++ dies with 0xC0000005 on MSVC 14.52 and 14.53. Set it in any build script, CI job or self-hosted-runner env that calls nvcc outside a build slot. (CireSnave board 682 D.)
