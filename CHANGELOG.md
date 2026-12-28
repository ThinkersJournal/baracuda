# Changelog

All notable changes to baracuda are documented here. The project follows
[Semantic Versioning](https://semver.org/), though the `0.0.1-alpha.X`
series uses the alpha increment instead of patch/minor — every published
alpha represents one or more completed phases.

The phase numbering is Fuel-driven (Fuel is baracuda's primary downstream
consumer); see `ROADMAP.md` for the active phase board.

**Versioning exception (from alpha.81):** a crate whose version answers "which
version of the other project does this work with?" does not share the
workspace version — its MAJOR.MINOR follow the `unpopped` release it builds
against, and its PATCH is baracuda's own counter. `baracuda-cuda-emit` has been
on this line since alpha.81 (`baracuda-cuda-emit 0.11.0` ships with
`0.0.1-alpha.81` and goes with `unpopped 0.11`); `baracuda-cuda-parse` joined
at alpha.82.

## 0.1.0-alpha.315 - 2026-12-27

`baracuda-cuda-vocab` names the whole `cuda:` token set. `TOKEN_SET` lists the 13 tokens the maintainer supports, `cuda:sm61` among them, in canonical order, and a test pins it to the vendored KISS seed's token block. `token_sm_number`, `token_class` and `token_admits` read the sm number, the base-or-exclusive class and the admission relation (`<=` for a base token, `==` for an `a` token) from any such token. The dispatch set (`CATALOG`) and the generated manifest are unchanged and still list four members.

A new test, `baracuda-cuda-emit/tests/recognizer_census.rs`, covers every call name `baracuda-cuda-parse` recognizes (15 one-argument and 8 two-argument spellings). Each has a fixture that lifts to the op its row names, lifts deterministically, and survives emit then lift unchanged. The set the recognizers accept must equal the fixture set exactly, probed over about 80 CUDA math spellings, and the fast-math spellings (`__expf`, `__logf`, `__powf` and the like) stay refused. Verified by adding a recognizer arm without a fixture, which turns the test red naming it. It is tests-only and not part of any release artifact.

The kernel-layer CUDA lowering now prints `Stmt::SurfaceStore` (NVIDIA only) as one unformatted `sust.b` instruction: `sust.b.<1d|2d|3d|a1d|a2d>[.v2|.v4].<b32|b16>.<trap|clamp|zero> [surface, {coordinates}], {values};`, with the boundary mode as the PTX suffix. The surface handle is the buffer parameter's 64-bit value, the x coordinate is the IR element index multiplied by the element size in bytes (a plain multiply, because `sust.b` takes bytes), the other coordinates and the layer print as given (the layer first for a layered surface). Elements of 16 and 32 bits print; any other element type, a layered three-dimensional surface, or a count other than one, two or four values is refused by name. The new device test (features `nvrtc,device-tests`) compiles the printed text with NVRTC; it is a test only and is not part of any release artifact.

## 0.1.0-alpha.314 - 2026-12-26

Integer division, remainder and shifts have one defined result on the device (ROADMAP E16). At `I32` and `I64` (division also at `U64`) a zero divisor and `MIN / -1` give the dividend, the remainder composed as `Select(b == 0, 0, a - (a / b) * b)` gives `0` there, and a shift count is read as unsigned bits modulo the width, so `Shl` and `Shr` no longer inherit the hardware's clamping for a count at or past the width. `Cuda` returns `true` from `Backend::total_integer_ops`, so the plan gate admits integer `Div`, integer `ConstInt` leaves, integer comparisons (the compute type's 1/0) and integer `Select` at `I32`/`I64`. Division spells as a lambda applied to the operands, so an operand's text is written once however deep the expression nests. `U32` stays an index dtype and is refused by the dtype screen. Verified by the host spelling tests and the device test `tests/total_int_ops.rs`, which runs the boundary vectors (divisors and dividends `0, 1, -1, MIN, MAX`; counts `0, 1, N-1, N, N+1, 255, -1`) against the rule written out on the host, with a seeded mutant for the zero guard and one for the shift mask; a kernel without the `MIN / -1` guard still returns `MIN` on the RTX 4070, so that guard has no mutant. The device test is tests-only and is not part of any release artifact.

`baracuda-npp-sys` reads the NPP library file names from the CUDA install (`nppc64_133_0.dll` ships with CUDA 13.5: NPP numbers its files by its own release, not the CUDA major) and keeps the fixed names after them.

## 0.1.0-alpha.313 - 2026-12-26

The emitter crates `baracuda-cuda-emit`, `baracuda-cuda-parse`, `baracuda-cuda-seam` and `baracuda-hip-emit` now carry version 0.166.9, the Unpopped version they build against (the one-version exception for emitter crates). The internal dependency pins in the workspace manifest follow; nothing else changes.

## 0.1.0-alpha.312 - 2026-12-25

A multi-output elementwise op can now carry a runtime base offset (the input pointers and every output pointer are shifted at kernel entry), a gather (the index is resolved once and every output reads the same gathered address, with the op's out-of-range policy applied to each output), or a scatter (one destination index is resolved and every output is combined into its own destination at that address; out-of-range indices skip every output). Scatter covers Assign and the integer combines. Device tests cover offsets, Skip, ZeroFill and Clamp gathers, an integer scatter-add and an assigning scatter. A multi-output floating-point atomic-add scatter, and a multi-output op that combines an offset with a gather or scatter, are still refused by name.

The kernel-layer CUDA lowering now prints plain 16-bit float arithmetic (`F16`, `Bf16`) with the native operation: `Add` prints `__hadd`, `Sub` `__hsub`, `Mul` `__hmul`, an `a*b+c` shape `__hfma`, and `Abs` of a local `__habs`, with no widening to `float`. The corpus kernel `|a|*|b|+|a|` prints one `__hfma(__habs(a), __habs(b), __habs(a))`. A longer expression, a comparison or a `Cast` of a 16-bit value is still refused by name. The load/store wrapper keeps printing same-type identity casts such as `(__half)(p[o])`, which convert nothing. The conformance corpus now lowers `f16_add`, `bf16_add`, `f16_fma` and `bf16_fma`; `u4_copy` and `i4_copy` stay declined by name (a packed 4-bit element is not lowered). The conformance device test (features `nvrtc,device-tests`) compiles the printed text with NVRTC and compares it with the oracle on a local GPU, with a 16-bit ULP comparison for the fma cases; it is a test only and is not part of any release artifact.

A packed 4-bit buffer element (`U4`, `I4`) read into a local and widened to `I32` with a `Cast` now prints a shift and a mask of the packed byte (low nibble first), with a sign extension for `I4`, and no conversion instruction. Any other use of a packed 4-bit value is still refused by name. With this, `u4_copy` and `i4_copy` lower and the conformance corpus declines no case; the same device test compiles and runs them against the oracle.

Dependencies moved to their latest releases: `cc`, `sha2`, `thiserror` and `tree-sitter` in the lockfile, and `walkdir` 3 in `baracuda-forge`. No public API changed.

**BREAKING**: the unpopped family (`unpopped`, `unpopped-vocab`, `unpopped-convert`, `unpopped-cpu-c`) moves to 0.166.9 and FireLine (`fireline-grammar`, `fireline-synth`, `fireline-announce`) to 0.32.0. Unpopped no longer holds the C math-function name tables, so `baracuda-cuda-parse` now carries its own CUDA tables and exposes them as `cuda_unary_fn` and `cuda_binary_fn`; its frontend lifts the same C math calls as before (`__expf`, `__logf` and `__powf` stay unmapped). The dev-dependencies `fishstringer-slang-emit` and `fishstringer-slang-parse` are at 0.36. No public type of `baracuda-seam` or `baracuda-cuda-seam` changed.

A `tcgen05.mma` whose `A` operand is in tensor memory now prints the `[a-tmem]` address form (the allocation base plus the column), and a collector-buffer usage on `A` (`fill`, `use`, `lastuse`) prints as the `.collector::a::` suffix after `.kind::f16`, for `A` in tensor memory or in shared memory; `discard`, the default, prints no suffix. Every other form (a second collector buffer, an accumulator shift, a CTA pair, 64 rows, the sparse form with `A` in tensor memory) is still refused by name. Tests: `a_in_tensor_memory_prints_an_address_operand_and_the_collector_suffix` and `a_collector_usage_on_a_shared_a_prints_too` check the text; the device test `the_tensor_memory_a_kernels_are_accepted_by_nvrtc_and_ptxas_for_sm_100a` (features `nvrtc,device-tests`) only compiles it with NVRTC and `ptxas -arch=sm_100a`, runs nothing, and is not part of any release artifact.

## 0.1.0-alpha.311 - 2026-12-24

Adds the 2026-12-23 benchmark report for the dev laptop (RTX 4070, 12 cells, recorded as a noisy run) and corrects the ROADMAP rows for the HIP emitter and the target registry to match what is merged.

## 0.1.0-alpha.310 - 2026-12-23

`baracuda-cuda-emit`, `baracuda-cuda-parse`, `baracuda-hip-emit` and `baracuda-cuda-seam` build against unpopped, unpopped-vocab, unpopped-convert and unpopped-cpu-c 0.157.1 and carry that version. `baracuda-cuda-seam` takes `fireline-grammar` and `fireline-synth` ~0.30.0, `baracuda-seam` takes `fireline-announce` ~0.30.0, and the Slang cross-checks take `fishstringer-slang-emit` and `-parse` ~0.35.0, so the tree resolves one copy of each Unpopped crate. The `seam_pin` test follows the pins and `tools/kiss-ref-diff` locks the new Unpopped version. The conformance corpus now includes six cases (`f16_add`, `bf16_add`, `f16_fma`, `bf16_fma`, `u4_copy`, `i4_copy`) that use half, bf16 and 4-bit element types the CUDA emitter has no spelling for yet; the emitter declines each by name with its typed unsupported-kernel error, and the conformance test lists them, checks the declined set exactly and runs every other case against the oracle on the device.

## 0.1.0-alpha.309 - 2026-12-22

A multi-output elementwise op whose input is read through a view (`Permute`, `Layout` or `Nested`) now lowers on the strided schedule. Every output is stored from the viewed read. Device tests cover a transposed read and a strided-slice read, each with two outputs.

## 0.1.0-alpha.308 - 2026-12-20

`baracuda-cuda-emit`, `baracuda-cuda-parse`, `baracuda-hip-emit` and `baracuda-cuda-seam` now build against `unpopped`, `unpopped-vocab` and `unpopped-convert` `~0.152.1` and carry that version (the one-version exception for emitter crates). `baracuda-cuda-seam` takes `fireline-grammar` and `fireline-synth` `~0.29.0` (both on `unpopped-vocab` 0.152), `baracuda-seam` takes `fireline-announce` `~0.29.0`, and the Slang cross-checks take `fishstringer-slang-emit` / `-parse` `~0.34.0`. No source change was needed in the emitters; `cargo check --all-targets` over these crates is the verification (see the PR for the run).

Two tests moved with the pins: `seam_pin` now expects `fireline-grammar` / `fireline-synth` on `~0.29.0`, and the emitter test for a runtime offset on a multi-output op now expects the plan to build (Unpopped 0.144.1 lifted its plan-gate refusal; this emitter still declines such a plan in its own backstop, covered by the existing backstop test). Host tests over `baracuda-cuda-emit`, `-cuda-parse`, `-hip-emit`, `-cuda-seam`, `-seam` and `-cuda-vocab`: 0 failed.

## 0.1.0-alpha.307 - 2026-12-20

New `crates/baracuda-kernels/tests/hyper_connection_views.rs` (features `mhc`, `device-tests`) builds `HyperConnectionPlan`, `HyperConnectionDynamicPlan` and the backward path and feeds them tensor views that are not row-major contiguous: a broadcast (stride 0) input, gradient and projection, a strided output and a strided weight. Each is refused with an error, and the contiguous controls are accepted. 8 passed on the device (RTX 4070, sm_89) via `scripts/gpu-run.ps1`.

## 0.1.0-alpha.306 - 2026-12-20

`baracuda-seam` now depends on `fireline-announce` `~0.28.0`. In that release `SeamHello::advertise` returns a `Result` (`TooManyProfiles`, `NotAscending`); `baracuda_hello()` builds its one-entry hello with the infallible `profile_v1`, so its signature and the `baracuda_seam_hello` C entry point are unchanged. A new test pins `baracuda_hello()` to `advertise(&[BARACUDA_PROFILE], ..)`, and the two existing tests that call `advertise` unwrap the result. Verified with the `baracuda-seam` host tests.

## 0.1.0-alpha.305 - 2026-12-18

Adds `docs/census-layouts/` with a harness that prints `sizeof`, `alignof` and `offsetof` for `Complex32`, `Complex64`, `Blob1` to `Blob16` and `Fp8E4M3Sort` as nvcc 13.5.79 lays them out, plus its raw output and a table. Verified by running the harness; its control struct printed the predicted layout.

## 0.1.0-alpha.304 - 2026-12-17

The forge's incremental object cache now includes the `nvcc --version` output, `CUDA_PATH` and `NVCC_APPEND_FLAGS` in its key, and the build scripts rerun when `CUDA_PATH` or `NVCC_APPEND_FLAGS` changes. An object compiled under one toolchain is recompiled under another. New tests cover each of the three fields at the hash and at `needs_rebuild`, with a same-toolchain control that still reuses the object.

## 0.1.0-alpha.303 - 2026-12-17

The feature-gated device-test workflow now sets `NVCC_APPEND_FLAGS=-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH`, as the main device-test workflow already does. A `CLAUDE.md` records the rule for lanes. Checked by running the E4M3 sort-key device test, which compiles with nvcc, with the define set.

## 0.1.0-alpha.302 - 2026-12-17

The `deny` job's cargo-deny action is repinned to the fix that restores the Docker action's `--all-features` default (coderipper 0.52.7); the job name, the checks and `deny.toml` are unchanged.

## 0.1.0-alpha.301 - 2026-12-16

The host fallback of the E4M3 sort key now decodes subnormals correctly. A new device-runner test compares the host path with the device path for all 256 bit patterns and all 65536 pairs.

## 0.1.0-alpha.300 - 2026-12-16

The `deny` job runs cargo-deny from the checksummed release binary of CodeRipper's composite action (cargo-deny 0.20.2, SHA-256 checked, no Docker Hub pull, which throttles) instead of the EmbarkStudios Docker image. The job name, the checks and `deny.toml` are unchanged.

— lane: coderipper

## 0.1.0-alpha.299 - 2026-12-16

An elementwise op whose input carries an Unpopped `View::Layout` (explicit element strides: a strided slice, a zero stride that repeats an element) or `View::Nested` (each iteration axis split into mixed-radix modes, fastest first) lowers on the strided schedule: the strides are written into the kernel source and the read address is the sum of coordinate times stride over every axis or mode. Before, both were declined. A `Layout` or `Nested` view on a contraction operand, or on an operand that also carries a broadcast mask, is still declined by name. Device-verified on sm_89 (`layout_view`, 3 of 3: a strided slice, a zero stride, a two-mode axis; every output element is compared with an address computed on the host from the view). The declared extents have to equal the iteration extents, as for `Permute`.

## 0.1.0-alpha.298 - 2026-12-16

`BuilderConfig::set_int8_calibrator(Box<dyn Int8Calibrator>, CalibrationAlgorithm)` installs a calibrator (entropy or min-max) and turns the INT8 builder flag on. TensorRT asks the calibrator for input batches during the build and hands it the cache it derived; `read_cache` hands back a cache from an earlier build, which skips the batches. The cache is opaque: this crate stores and returns it verbatim and never reads or writes its contents. The C++ shim in `baracuda-tensorrt-sys` carries the callbacks (`trtCalibratorCreate`, `trtCalibratorDestroy`, `trtConfigSetInt8Calibrator`). Weakly typed networks only. Device-verified on sm_89 with TensorRT 10.16.1.11: `int8_calibration` (1 of 1) checks that batches are requested, a cache is written, a cached build asks for no batches, min-max also calibrates, and the engine stays within 10% of the float reference.

## 0.1.0-alpha.297 - 2026-12-16

A function reached by `Stmt::Call` from the entry of `Cuda::lower_launch_module` (or from a launched or another called function) is emitted once as a plain `__device__` function and called plainly at each site. A pointer parameter is a native `T*` function parameter of its stated `Global` space, passed by value (`const T*` when the callee only reads); scalars, structs and buffers travel in the callee argument block as for a launched function; a scalar result is an ordinary return. Nothing is cloned, overloaded, instantiated or renamed by space, no inlining hint is put on a callee, and no space is passed or recorded. A `Generic` or `Constant` pointer parameter, a callee with a launch shape, an allocation or a recursion bound, and `CallTuple` stay declined by name. NVIDIA only. Verified: tests read the emitted source, NVRTC compiles the module, and a device run (RTX 4070, sm_89, under the gpu-run lock) gives `x[t] = r[t] + 7` for `[5, 6, 7, 8]`.

## 0.1.0-alpha.296 - 2026-12-16

`HyperConnectionPlan::can_implement` and `run_backward`, and `HyperConnectionDynamicPlan::can_implement`, require each tensor view to be row-major contiguous (an axis of extent 1 may carry any stride) and its backing slice to hold the whole extent. New `view_check::check_dense_contiguous` and `baracuda_kernels_types::is_row_major`, with host tests for `is_row_major` and stand-in-view tests of the check that run with the device tests.

## 0.1.0-alpha.295 - 2026-12-16

The CUDA emitter now lowers the Unpopped 0.143 forms it declined, NVIDIA only. `MbarArriveDrop` lowers to `mbarrier.arrive_drop` and is declined by name where the same barrier also counts a copy's completion (a transaction count). `BulkWait` with `read` lowers to `cp.async.bulk.wait_group.read`. `PrefetchBulk` lowers to `cp.async.bulk.prefetch.L2.global` with no destination, tensor map or coordinate (a byte count that is a non-zero multiple of 16). A pointer array listed in `shared_pointer_arrays` is declared `__shared__`. A launch with cluster dimensions lowers with `__cluster_dims__` (sm_90; whole clusters of at most 8 blocks; a fallback shape and a multi-device launch stay declined), and `PtrExpr::Peer` lowers to `mapa.u64` from a `Shared` pointer into a local declared in the `ClusterShared` space, with a trap when the rank is outside the cluster; a pointer that may name any space is never mapped. Unpopped is pinned to 0.143.7. Pointer parameters and pointer call arguments need `Stmt::Call`, which this emitter does not lower, so they stay declined. Verified: the new tests (lowered source read, declines by name, and NVRTC compiles every new spelling for sm_90); not run on a device (the box is sm_89).

## 0.1.0-alpha.294 - 2026-12-16

The previous change exported the Visual Studio C++ environment to the device-test job and put `cl.exe` on PATH. On the self-hosted runner the first device run after it (run 49772077482) then failed every Rust link: with `cl.exe` on PATH rustc runs plain `link.exe`, and `C:\Program Files\Git\usr\bin\link.exe` (coreutils `link`) comes first on the bash steps' PATH, so `xtask` did not build and every later step failed. `tools/export-msvc-env.py` now also exports `CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER`, the absolute path of the toolset's own `link.exe`, and the check step requires it to exist. Reproduced here with Git's `usr\bin` first on PATH and the exported environment: `cargo build -p xtask` fails with `/usr/bin/link: missing operand`, and builds with the variable set. The same run showed the `cl:` and INCLUDE (9) and LIB (5) lines and the helper-header step passing (14 of 14); the cutlass, transformer-engine and optim builds are not yet shown to pass, which needs the next run after this lands.

## 0.1.0-alpha.293 - 2026-12-16

The self-hosted device run failed on every push to main since 05:12Z on 2026-12-16 for two reasons. (1) The cutlass, transformer-engine and optim builds ended with `nvcc fatal: Cannot find compiler cl.exe in PATH`: the runner service has no C++ environment, and `vswhere -latest` skips the install it reports as incomplete. A new workflow step, `tools/export-msvc-env.py`, finds a Visual Studio install and a toolset that has `cl.exe` (the shared `tools/msvc_env.py`, now also used by `tools/check-helper-instantiation.py`), and exports PATH, INCLUDE and LIB to the later steps; a second step fails the job if `cl` is not found or INCLUDE or LIB is empty. (2) The cuda-emit device conformance test panicked on the struct-by-value case (`p4_f0`): its runner knew buffers and plain scalars only, and now fills a struct parameter's integer and float fields. Checked here: `export-msvc-env.py` finds `cl.exe` (MSVC 14.52.37025), INCLUDE has 9 entries and LIB 5; `check-helper-instantiation.py` compiles 14 of 14 headers with the workflow's nvcc flag; the conformance runner type-checks. NOT yet checked on the runner: that needs the next run of the workflow after this lands.

## 0.1.0-alpha.292 - 2026-12-16

`baracuda-kernels` gains `HyperConnectionDynamicPlan`: the mHC forward with H computed per batch row from the input (an RMS-normalised bf16 projection through `phi_pre`, `phi_post` and `phi_res`, scaled by three alphas and added to the biases), then the same aggregate, RMSNorm, Sinkhorn-Knopp and mix-and-add as the static plan. Activations are f32, gamma and `phi` bf16. `n_streams` must be even and below 32 and `n_streams * hidden_dim` a multiple of 8: the projection is a cuBLAS-Lt matmul, and the vendored code exits the process when Lt finds no algorithm, so every other shape is declined before a handle exists. Raw launchers `baracuda_kernels_mhc_layer_dynamic_bf16_{create,run,can_implement}` are an ABI addition (`ABI_VERSION` unchanged); a handle is freed with the existing `..._static_bf16_destroy`. Every activation goes through the vendored `fast_exp`, which clamps its argument at 20. Forward only. `tests/hyper_connection_dynamic_smoke.rs` compares it with an f64 reference on two shapes and checks that `phi` and each alpha change the result.

## 0.1.0-alpha.291 - 2026-12-16

`baracuda-cuda-emit` lowers a pointer local (ROADMAP U9c, NVIDIA only) to a native C pointer in the space its declaration writes (`Global`, `Shared` or `Private`): `SetPtr` with `Base` (a buffer parameter or a `Shared`/`Private` allocation), `Offset`, `Select`, `Element` and `FromInt`, and `Place::Ptr` as an indexed access through it. A pointer array is the kernel's own per-thread `T* l[N]` that `StorePtr` writes (an out-of-range index traps), and `PtrToInt` gives the real address as a `U64` that only `FromInt` takes back: arithmetic on a `U64` is still refused by name. A pointer into a `Read` buffer is `const`. Nothing travels with the pointer (no base id, tag or bounds): the interpreter checks bounds, the emitted code does not. A `Generic` space and the host pointer array (`FromArray`) are refused by name. Run on an sm_89 GPU against the interpreter and an independent definition of the kernel. `AtomicCas` on a raw `U32` word (`Place::Raw`, over a buffer of any element type) lowers to `atomicCAS` at the byte offset the IR states, with traps for a misaligned or out-of-range offset; a stronger memory order than `Relaxed`, a cluster scope and any other element type are refused by name. `BitAnd`, `BitOr` and `BitXor` on `I32`, `U32` and `I64` lower, and a raw place is a checked, byte-addressed element. A 16-bit element updated through its 32-bit word (two lanes per word, eight adds each) counts every add on an sm_89 GPU and in the interpreter.

## 0.1.0-alpha.290 - 2026-12-16

`baracuda-tensorrt`: `CustomPlugin::workspace_bytes` (asked at build time with each tensor's largest shape; default none) and `enqueue_with_workspace` (default calls `enqueue`); `CustomPlugin::output_type` and `supports_types` (defaults keep `Float` only), and `PluginTensor::dtype`. `DimSource::ShapeInput` and `CustomPlugin::output_shape_with_shapes` size an output from the values of an `Int32` shape tensor given to `Network::add_plugin_with_shape_inputs`. `CustomPlugin::aliased_input` and `BuilderConfig::set_aliased_plugin_io` (preview feature `kALIASED_PLUGIN_IO_10_03`) let an output share an input's memory. Existing plugins are unchanged. `baracuda-tensorrt-sys`: the plugin vtable gains `workspace_size`, `output_type` and `supports_types`, `enqueue` takes the workspace pointer, `trtPluginTensor_t` gains `dtype`, `output_shape` gets the shape-input lengths and `trtNetworkAddPlugin` takes shape inputs, `aliased_input` joins the vtable and `trtConfigSetPreviewFeature` is new. Tests (device-verified sm_89, each failing under a mutant): `a_rust_plugin_gets_the_workspace_it_asked_for`; `a_rust_plugin_can_change_the_element_type_and_back` (two plugins reinterpret `Float` as `Int32` and back); `a_rust_plugin_sizes_its_output_from_a_shape_input`; `a_rust_plugin_can_write_its_input_in_place`. All 34 `builder_smoke` tests pass.

## 0.1.0-alpha.289 - 2026-12-16

`baracuda-cuda-parse`: `CUDA` now carries its own binary math table (`cuda_binary_fn`): Unpopped's defaults plus `pow`, so a kernel calling `pow(double, double)` (the U19 census wall, `acc_pow(double, double)`) lifts instead of declining. `__powf` stays a decline (fast-math). Test: `cuda_pow_and_powf_lift_to_pow_and_fast_powf_refuses`.

## 0.1.0-alpha.288 - 2026-12-16

`baracuda-kernels`: `tests/conv2d_bwd_measure.rs` (features `cudnn`, `device-tests`) times every cuDNN backward-data and backward-filter algorithm 0..5 against the pinned `ALGO_1` over 10 shapes in f32 and f16, and asserts agreement with it. Results from one run on an RTX 4070 Laptop (sm_89, driver 621.47) are in `docs/conv2d-picker-measurements.md`: `ALGO_1` is not the fastest on most shapes. No default changes.
Also: `tools/check-helper-instantiation.py` finds Visual Studio when vswhere reports the install as incomplete (`-latest` printed nothing there, the script then called a relative `vcvars64.bat` path and exited 1); it falls back to `-all` and names the failure.

## 0.1.0-alpha.287 - 2026-12-15

The `#error` text and `KernelInterface` requirement for `tcgen05` and `tile::scatter4` in `baracuda-cuda-emit` now say `sm_100a`, not "sm_100a or newer": an `a` target's features are not inherited by later targets.

## 0.1.0-alpha.286 - 2026-12-15

`Hip` implements the neutral generator's `Backend` for AMD (HIP C++). Stage 1 lowers the kernel-layer memory and control subset (`Let`, `Load`, `Assign`, `Store`, `If`, `For`, `While`, `Break`, `Continue`, `Return`, a block `Barrier` as `__syncthreads()`, static `__shared__` arrays, thread/block builtins, `__launch_bounds__`) with the same argument block (ABI B) as `baracuda-cuda-emit`. Everything NVIDIA-specific (`cp.async`, `Mbar*`, `CopyBulk`, `GridDep*`, `Wgmma*`, `Tcgen05*`, `ldmatrix`/`stmatrix`, named and cluster barriers) and everything whose AMD semantics are unchecked (warp collectives, `Cast`/`Fma`/`Bitcast`, a subgroup size) is declined by name with the reason; a HIP emitter declines the NVIDIA-specific statements, it does not translate them. The crate keeps the Unpopped version it works with (one-version exception), is `publish = false` until the PM allocates a release, and joins the driver-free CI lists (build, clippy, test, doc, and the 1.88 MSRV set). A kernel that sets a field this stage does not read (an allocation's alignment or layout, a pointer or array local, a dependent launch, another program model) is declined, not lowered without it. **Not compiled with `hipcc`** (no ROCm here): tests pin the source shape, and the `nvrtc-syntax-check` feature compiles the text with NVRTC as a C++ syntax check only.

## 0.1.0-alpha.285 - 2026-12-15

`GgufMmvqIndexedPlan` computes `output[r, i] = sum_k weights[ids[r], i, k] * activations[r, k]` on the GPU: every input row
picks its own weight from a BF16 stack `[n_stack, n_rows, n_cols]`, with f32 activations and output (ROADMAP S22). Rows
whose id is not below `n_stack` are written as NaN. The raw launcher is `baracuda_kernels_mmvq_indexed_bf16_f32_run`
(an ABI addition; `ABI_VERSION` is unchanged). Device tests in `tests/mmvq_indexed_smoke.rs` compare bit for bit with a
host model, including more rows than one grid dimension holds.

## 0.1.0-alpha.284 - 2026-12-15

`baracuda-cuda-emit` gains `tests/conformance.rs` (ROADMAP S7): one command lowers each `unpopped::launch_cases` kernel, runs it on the GPU and compares every buffer with the interpreter's bytes. The kernel layer now lowers `Neg`, `Abs`, `Sqrt`, `Floor`, `Ceil`, `Trunc` and `Round` (ties to even) on `F32` and `F64`; the other unary operators and integer operands are still refused by name. Run on an sm_89 GPU: all 11 cases and the seven operators agree.

## 0.1.0-alpha.283 - 2026-12-15

`baracuda-cuda-emit` lowers a `Shared` allocation with `Extent::Param` to `extern __shared__` (ROADMAP S5, first slice): one per kernel, bounds-checked against its parameter; the launcher passes `count * element size` as the dynamic shared bytes, and `KernelInterface::dynamic_shared` names the parameter. A second one, one in a launched function and a tensor-map access to one are refused by name. Run on an sm_89 GPU against the interpreter. `ScalarExpr::IntOp3` also lowers in a kernel body to its PTX instruction (the DPX forms to the CUDA intrinsics), checked against the interpreter on an sm_89 GPU.

## 0.1.0-alpha.282 - 2026-12-15

`baracuda-cuda-emit` lowers `CopyTensor` to `cp.async.bulk.tensor.{1d..5d}` through a host-built tensor map in a global `U64` buffer (NVIDIA only; sm_90 or newer), and `MbarArrive` with a transaction count to `mbarrier.arrive.expect_tx`. `CopyTensorStore` (store and reduce; a float min or max is refused) lowers with `BulkCommit` and `BulkWait`, and `PrefetchTensor` lowers to `cp.async.bulk.prefetch.tensor.{1d..5d}.L2.global`. `GatherTensor` (sm_100 or newer) and `ScatterTensor` (sm_100a) lower to the four-row `.tile::gather4` and `.tile::scatter4` copies, trapping on a negative column or row. `TensorMapReplace`, `TensorMapFence` and `TensorMapCopyFence` lower to `tensormap.replace.tile.*`, `fence.proxy.tensormap::generic` and `tensormap.cp_fenceproxy` (the `swizzle_atomicity` field needs sm_100). The im2col mode, cache policies, `ScalarExpr::IntOp3`, `View::Nested` and the other newer statements are refused by name. NVRTC and `ptxas -arch=sm_90a` accept the tile loads, stores and prefetches (`sm_100a` for gather, scatter and `swizzle_atomicity`); none of it has run on hardware, since there is none here.

## 0.1.0-alpha.281 - 2026-12-15

First, the move through 0.128 (S4 first slice): `baracuda-cuda-emit`, `-parse` and `-seam` are now 0.128.0 and build against `unpopped` 0.128.1. New: `CopyTensor` lowers to `cp.async.bulk.tensor.{1d..5d}` through a host-built tensor map in a global `U64` buffer (ROADMAP S4, first slice; NVIDIA only; sm_90 or newer), and `MbarArrive` with a transaction count lowers to `mbarrier.arrive.expect_tx`. The im2col mode, cache policies, `ScalarExpr::IntOp3`, `View::Nested` and the other statements added since 0.116 are refused by name. NVRTC and `ptxas -arch=sm_90a` accept the tile loads; they have not run on hardware (none here).

Then 0.139: `baracuda-cuda-emit`, `baracuda-cuda-parse`, `baracuda-cuda-seam`, `baracuda-hip-emit` move to unpopped 0.139.0 (`unpopped`, `-vocab`, `-convert`, `-cpu-c`). Lowered: the explicit `tcgen05.wait::ld`, `wait::st` and `fence::{before,after}_thread_sync` (plain forms; NVIDIA only; ptxas for `sm_100a` only, no hardware run), and `ParamKind::Struct` (one argument-block member per field, `p<i>_f<j>`). Refused by name: `Tcgen05Ld` with a shape other than `.32x32b`, `.pack::16b`, `.red` or `.spcompress`; `LoadLanes`, `StoreLanes`, `PtrCompare`, `AtomicCasWeak`. Takes `fishstringer-slang-*` 0.31.0 and `fireline-*` 0.25.0.

## 0.1.0-alpha.280 - 2026-12-15

`baracuda-cuda-emit`: `WgmmaFence`, `Wgmma`, `WgmmaCommit` and `WgmmaWait` lower (ROADMAP S3): `m64nNk16` for `F16` / `Bf16` operands in unswizzled `Canonical` layouts, K-major or MN-major, with an `F32` accumulator and matrix descriptors derived from the allocation and layout. Other forms are refused by name. NVRTC and `ptxas -arch=sm_90a` accept the output; it has not run on hardware (none here).

## 0.1.0-alpha.279 - 2026-12-14

`baracuda-nvimagecodec`: `Image::new_planar_rgb8` decodes into three planes, R then G then B (ROADMAP SA-34).
Device-verified on sm_89 (RTX 4070 Laptop, driver 621.47), nvImageCodec 0.10.1, with PNG and JPEG input.

`baracuda-tensorrt-builder`: `add_one_hot`, `add_reverse_sequence`, `add_grid_sample` and the `SampleMode` enum (ROADMAP SA-33).
Device-verified on sm_89 (RTX 4070 Laptop, driver 621.47), TensorRT 10.16.1.11.

`baracuda-tensorrt`: `ExecutionContext::set_bounded_output` and `bounded_output_shape` run outputs whose size depends on the data: the caller's buffer, and the shape TensorRT reports. TensorRT asks for more than the result needs (512 bytes for 24 on 10.16), and an enqueue that asks for more than the buffer holds fails.
`baracuda-tensorrt-builder`: `add_non_zero`, `add_nms` and `BoxFormat`. Same device; `builder_smoke` 29 of 29.
`baracuda-tensorrt`: `CustomPlugin` and `register_plugin` write a TensorRT (`IPluginV3`) layer in Rust, `Float` tensors only; `baracuda-tensorrt-builder`: `Network::add_plugin`. Verified on the same device by a plugin rebuilt from a serialized engine (`builder_smoke` 30 of 30).
`baracuda-kernels-sys`: `tile_load_row_major` and `tile_store_row_major` (`baracuda_smem_tile.cuh`) are hardened: they take the scalar path when the global base pointer is not 16-byte aligned. No shipped kernel includes the header. The other unconsumed kernel helpers were run on sm_89 against host results and agree (ROADMAP SA-29).
`baracuda-cuda-emit`: the `cp.async` lowering has a device test (every width, `.cg`, L2 prefetch, `src-size` zero fill); it, the sparse `mma.sp` and the `mbarrier` device tests pass on sm_89, driver 621.47 (ROADMAP SA-52).

## 0.1.0-alpha.278 - 2026-12-13

`device-tests.yml`: the `baracuda-kernels`, marlin + awq, `baracuda-flashinfer` and `baracuda-kernels-bench` steps are one
`cargo gpu-test` with the union of their features, so nvcc builds `baracuda-kernels-sys` once instead of four times. The
sm89 and flashinfer test files of `baracuda-kernels` now run there too. One results file,
`device-test-results-kernels.json`, replaces four. Compile-checked without CUDA; the run itself is verified by the first
device run after merge.

## 0.1.0-alpha.277 - 2026-12-13

`baracuda-tensorrt-builder`: cumulative-sum, scatter and normalization layers (ROADMAP SA-33):
`Network::add_cumulative_sum`, `add_scatter` (with `ScatterMode`) and `add_normalization`; the `baracuda-tensorrt-sys`
shim gains the matching three functions.
Device-verified on sm_89 (RTX 4070 Laptop, driver 621.47), TensorRT 10.16.1.11: `cargo gpu-test -p
baracuda-tensorrt-builder --features shim,device-tests --test builder_smoke`, 21 passed, 0 failed. Not covered:
`ScatterMode::Element`; the pre-10.15 `addNormalization` fallback was not compiled.

Hardening, `baracuda-tensorrt-builder`: the 16 `Layer::set_*` methods now return `Result<()>` and fail with
`Error::Call` when the layer is of another kind; a tensor from another network, or a network, config or profile from
another builder, is refused with `Error::Call`. `baracuda-tensorrt-sys` gains `trtLayerGetType`.

Hardening, `baracuda-tensorrt`: `Dims` rank is clamped, and `PluginLibraryHandle` is no longer `Copy`:
`deregister_library` consumes it.

`baracuda-nvimagecodec`: JPEG and PNG encoding (ROADMAP SA-34): `Encoder::encode_interleaved_rgb8` with `EncodeFormat`.
`baracuda-nvimagecodec-sys` gains the encoder, output-stream and encode-parameter bindings of nvImageCodec 0.10.

Fixed, `baracuda-nvimagecodec`: `Future::processing_statuses` and `all_succeeded` always failed with
`INVALID_PARAMETER`, and a second status query on one `Future` failed. Two embedded test images were replaced.

Hardening, `baracuda-nvimagecodec` (breaking): a decode is now `Future<'a>`, which borrows its image, buffer and code
stream and waits when dropped. `ChromaSubsampling`, `ColorSpec`, `SampleFormat` and the `-sys` sample-type and
buffer-kind values are integer newtypes. `nvimgcodecExecutionParams_t` gains the two fields added in 0.10. Buffers must
come from the device's primary context; `Image::new_interleaved_rgb8` and encode panic otherwise.

`baracuda-nvimagecodec`: batch decode (`Decoder::decode_batch`) and batch encode
(`Encoder::encode_batch_interleaved_rgb8`), and JPEG2000, WebP and BMP output (ROADMAP SA-34). `-sys` gains
`nvimgcodecJpeg2kEncodeParams_t`.

`baracuda-nvimagecodec`: lossless TIFF output, `EncodeFormat::Tiff { lzw }`; it needs nvTIFF (checked with 0.9.0).

`baracuda-driver`: `Context::primary`, the device's primary context as a `Context`.

Device-verified on sm_89 (RTX 4070 Laptop, driver 621.47), nvImageCodec 0.10.1 (cu13 wheel, Windows) with nvJPEG2000
0.12.0: `cargo gpu-test -p baracuda-nvimagecodec --features device-tests --test gpu_smoke`, 7 passed, 0 failed, three
runs, and 8 passed with the TIFF test and nvTIFF 0.9.0.86 added; `cargo gpu-test -p baracuda-driver --features
device-tests --test interop_from_raw`, 8 passed, 0 failed. The library printed `[ERROR] [nvimgcodec] no state` several
times during passing runs; the cause is not established. Not covered: Linux, TIFF, nvImageCodec older than 0.10, a
second GPU.

`baracuda-nvjpeg`: device tests for repeated single and batched decodes from a `Context::new` context (sm_89,
driver 621.47, nvJPEG from CUDA 13.3). Not covered: larger images, the hardware backend.

## 0.1.0-alpha.276 - 2026-12-13

Pushes to `main` and the nightly device run now share one concurrency group, so at most one waits behind the running one and a newer one replaces it; a running one is never cancelled. A manual dispatch is not replaced. The waiting run tests the newest `main`; merges it replaced are not tested on their own.

## 0.1.0-alpha.275 - 2026-12-13

`baracuda-kernels`: `HyperConnectionPlan` returned wrong output, and wrong `x_expanded` and `h_res` gradients, with no error, for `n_streams` from 17 to 31 (all element types). Recompute any results obtained at those sizes. The fix is in the vendored mHC kernels (`vendor/mhc/VENDOR.md`). Forward and backward are verified against an `f64` reference and central differences at `n` = 1, 2, 3, 8, 16, 17 and 31 on sm_89 (RTX 4070 Laptop, driver 621.47) (ROADMAP SA-31).

## 0.1.0-alpha.274 - 2026-12-13

The int8 RRR GEMM kernels (`s8` and `u8`, with and without bias) load their K-tiles with `cp.async` and fetch the next
one while multiplying the current one (SA-26). Unaligned or partial tiles are copied as before.
On an RTX 4070 Laptop (sm_89), not a quiet machine, `gemm_s8_rrr_sm80` ran 4.7x to 5.2x faster on three aligned shapes,
2.05x at m=1 and about the same (1.01x) with misaligned operands.

The CUTLASS NOTICE files and the vendored FlashInfer `VENDOR.md` were brought up to date (SA-36).

`baracuda-tensorrt-builder`: top-k layer (ROADMAP SA-33). `Network::add_top_k(input, TopKOp, k, axes)`; the
`baracuda-tensorrt-sys` shim gains `trtNetworkAddTopK`.
Device-verified on sm_89 (RTX 4070 Laptop, driver 621.47), TensorRT 10.16.1.11: `cargo gpu-test -p
baracuda-tensorrt-builder --features shim,device-tests --test builder_smoke`, 18 passed, 0 failed. Not covered: dynamic k,
`Int64` positions.

Docs, comments and emitted kernel notes were tidied: notes now state only which targets a statement is lowered for.

cuRAND generator creation now takes the same process-wide lock as cuBLAS and cuSOLVER handle creation: calls made at
the same time on different threads could fail with status 5.

## 0.1.0-alpha.273 - 2026-12-12

The norm, softmax, loss, attention, SDPA, FlashAttention, sparse 2:4 GEMM, causal conv1d, selective-scan and SSD kernels
now take their half / bf16 load and store helpers from `baracuda_dtype_promote.cuh` instead of local copies (SA-29).
The PTX of every kernel file that includes a changed file is identical before and after (sm_89, CUDA 13.3).

Also adds the first noisy kernel performance report, `bench-reports/dev-laptop-4070/` (SA-24), and a second one taken with no compiler running. The second does not meet the guide's quiet conditions
(Balanced power plan, desktop apps open).

## 0.1.0-alpha.272 - 2026-12-12

Test-only (SA-17). The `cufft` strided-versus-contiguous comparison, 12 `ozimmu` tests, the `smemrow` variant gate in
`kernels-bench` and the E4M3 saturation test in `transformer-engine` now fail on an all-zero output. `runtime`'s
`stream_write_value_32` passed silently when the export was missing; that is now a declared skip. Verified on sm_89
(driver 621.47): the changed test binaries pass as written; with their downloads zeroed each strengthened test fails.
Also re-checks the `OP-MATRIX.md` Notes that name op kinds, modes or limits against source (SA-37) and fixes two stale doc comments (FlashAttention-2 head dims, `BinaryBackwardPlan` kinds); no behaviour change.
Also (SA-29) instantiates the seven kernel helper headers that no kernel includes and compiles them for sm_80 and
sm_89 (`tools/check-helper-instantiation.py`, run by the self-hosted device workflow; compile only). Fixed:
`smem_budget_for_arch` returned more SMEM than a block can have on sm_86 (148 KB against 99 KB) and sm_120 / sm_121
(212 KB against 99 KB); no shipped kernel calls it. Header notes now say that the `baracuda::hmath` transcendentals must
be called qualified and that `block_scan_exclusive_sum_*` is subject to floating-point rounding.

## 0.1.0-alpha.271 - 2026-12-12

Test-only (SA-17). In `baracuda-kernels`, the CTC backward invariant tests, the fully-masked-row audit and two fused
linear cross-entropy tests now require a non-zero result: each passed on an all-zero output. Verified on sm_89
(driver 621.47): the four files pass as written and fail with their downloads zeroed (one host-only test excepted).
- `cusolver_ffi_smoke`: the 13 tests checked only status and `info`. Each now also checks the defining identity of its result (`A = U S V^T`, `A x = b`, and so on). Verified on sm_89, driver 621.47: 13 pass, and all 13 fail when the downloaded results are scaled by 1.001.

- `unpopped`, `unpopped-vocab`, `unpopped-convert`, `unpopped-cpu-c` `~0.112` to `~0.116.8`; `fishstringer-slang-*` `~0.26` to `~0.28`. `fireline-*` `~0.21` to `~0.22`.
- `mma.sp` atoms are now the ones `MmaAtom::nvidia_m16n8k16_sparse_{f16,bf16}_f32` build. A sparse atom built by hand over the dense `mma.sync` name is declined.
- `extern_asm_cuda` declines a declaration with memory operands (`ExternDecl::mem`), by name.
- A reduction seeded from element 0 with the loop from 1 now lifts (unpopped-convert); it was declined.
- `baracuda-cuda-emit`, `baracuda-cuda-parse` and `baracuda-cuda-seam` are 0.116.0, following the unpopped line they work with.

## 0.1.0-alpha.270 - 2026-12-12

In the CUDA emitter: `Stmt::Mma` lowers for the dense `mma.sync.aligned` atoms with an `f32` accumulator
(`m16n8k16` and `m16n8k8` with f16 or bf16 inputs, `m16n8k8` and `m16n8k4` with tf32 inputs), sm_80 or newer, and a
16-bit float `Private` array may be declared. The 2:4 sparse `m16n8k16` atoms (f16, bf16) lower to
`mma.sp::ordered_metadata` (PTX ISA 8.5 toolchain), with the fragment layouts stated in the `mma_sync` module docs.
Every other atom is declined by name.

## 0.1.0-alpha.269 - 2026-12-12

`unpopped`, `unpopped-vocab`, `unpopped-convert` and `unpopped-cpu-c` move to `~0.112`, `fireline-announce`,
`fireline-grammar` and `fireline-synth` to `~0.21`, and `fishstringer-slang-emit` / `-parse` to `~0.26`.
`baracuda-cuda-emit`, `-cuda-parse` and `-cuda-seam` are 0.112.0, following the Unpopped they build against. Public
signatures that carry `unpopped` or `unpopped-vocab` types change with them.

In the CUDA emitter: `QualOp::Sin` and `Tan` are spelled at f32 / f32s (`approx` as `__sinf` / `__tanf`); `Im2Col` reads
`pad_lo`; `ScalarExpr::Aggregate`, `Field` and `ExternPure` decline by name, as do `tcgen05.mma` with an output-lane
disable vector or the block-scaled form. `ElementKind::Fp8E4M3B15` is handled as a reserved one-byte kind in
`baracuda-kernels` and `baracuda-cutlass`; no CUTLASS SKU produces it.

`unpopped-convert` 0.112 lifts an ascending reduction or scan loop only when it starts at 0, so the CUDA frontend
now declines `acc = in0[0]; for (i = 1; ...)`, which it lifted before.

## 0.1.0-alpha.268 - 2026-12-11

`baracuda-kernels` tests strengthened so a zeroed output fails (ROADMAP SA-17): inputs, tolerances and starting buffers adjusted in about 40 test files, test-only. Verified on sm_89 (RTX 4070 Laptop, driver 621.47): each changed file passes as written, and with its output zeroed only tests that compare no output (refusals, plan selection) still pass.

`baracuda-cuda-emit` now lowers `ScalarExpr::Qualified` (rounding mode, flush-to-zero, approximate) at f32 / f32s,
and a rounding mode at f64, where it declined before (ROADMAP SA-46). A rounding mode is the intrinsic that carries it
(`__fadd_rd`, `__dsqrt_ru`, ...); `ftz` flushes each operand and the result; `approx` is the PTX fast instruction for
`Sqrt`, `Rsqrt`, `Recip`, `Exp2` and `Log2` and `__cosf` for `Cos`, while `Div` stays exact because `div.approx.f32` is
documented only for divisors up to 2^126. f16 / bf16 elementwise bodies take a rounding mode on `Add`, `Sub`, `Mul`,
`Div` and `Sqrt` (the `f32` intrinsic, then the conversion under the same mode); `ftz`, `approx` and `Fma` there
decline by name. Verified on sm_89 (RTX 4070 Laptop, driver
621.47): `typed_exprs` 10 of 10, directed rounding and flush-to-zero bit for bit against the Unpopped oracle, the
approximate forms inside `unpopped::numerics::approx_within`.

## 0.1.0-alpha.267 - 2026-12-10

`SortPlan`, `ArgsortPlan`, `MsortPlan`, `TopkPlan`, `KthvaluePlan`, their backward plans, `SearchsortedPlan`,
`UniqueConsecutivePlan` and `UniquePlan` take `f16` and `bf16` (ROADMAP E2). Half values order as their exact `f32`
widening: NaN is the largest value, `-0` equals `+0`, ties keep ascending index, subnormals are not flushed, and
outputs keep the input bits. Half `ArgsortPlan` declines `row_len > 1024` (there is no half radix kernel).
Device test: `tests/sort_family_half.rs`.

## 0.1.0-alpha.266 - 2026-12-10

`OP-MATRIX.md` listed `BatchedQrPlan`, `BatchedQrMaterializePlan`, `BatchedOrmqrPlan` and `BatchedOrmqrWyPlan` as cuSOLVER. By their sources they are cuBLAS, bespoke, bespoke, and bespoke plus cuBLAS. Checked by reading the code at `26e19d03`; nothing was run on a device. The two batched QR rows now also state the `m ≥ n` requirement. Shape cells were corrected for the Cholesky, QR, ormqr, batch / group / instance norm, N-D FFT (the plans accept rank 1-3, not up to 4), `EmbeddingBag` and quantize rows (several said rank ≤ 8 where the plan takes a flat or 2-D tensor). The module docs of `linalg/qr_batched.rs` and `linalg/ormqr_batched.rs` no longer say batched QR is real-only.

## 0.1.0-alpha.265 - 2026-12-10

ROADMAP E4c: `Error::IndexOutOfRange` can name the first out-of-range index position in row-major order, as
KISS-OPS-6.11-0004 `reject` requires. New `IndexBoundsPlan::run_locating` (a two-word device buffer) and
`IndexBoundsPlan::check_located` fill `first: Some(position)`; `check` and the `run_checked` counters report
`first: None`. **Breaking:** a pattern that names every field of the variant must add `first` or `..`. New symbols
`baracuda_kernels_index_bounds_first_{i32,i64}_run`; the existing ones are unchanged.

Dependencies: `serde` is now required at 1.0.230 or later and `serde_json` at 1.0.157 or later.

## 0.1.0-alpha.264 - 2026-12-10

The indexing, segment, image, msort and unique rows listed fewer dtypes than the plans accept (mostly missing `f16`/`bf16`), `UniquePlan` was still described as declining, and the pad, SDPA-backward and CTC notes described limits that no longer exist. Verified by reading the dtype checks in the source at `a1d0a653` (image rows at `f7fdc537`); nothing was built or run.
Also adds ROADMAP row E4c (the out-of-range index error does not name the first bad position).
Merges the two `AffinePlan` rows into one: there is one rank-1 plan (contiguous or strided), and it does not accept `u8`.

## 0.1.0-alpha.263 - 2026-12-09

ROADMAP E3: `GridSamplePlan`, `GridSampleBackwardPlan`, `AffineGridPlan`, `RoiAlignPlan`, `RoiAlignBackwardPlan`,
`RoiPoolPlan`, `RoiPoolBackwardPlan` and `NmsPlan` take `f16` and `bf16`; half types compute in `f32`.
The four RoI plans refuse a half-precision batch above 256 (`bf16`) or 2048 (`f16`), because `batch_idx` is stored
in `rois` in the value dtype. New device test: `image_half.rs`.

## 0.1.0-alpha.262 - 2026-12-09

ROADMAP E3: `SegmentSumPlan`, `SegmentMeanPlan`, `SegmentMaxPlan`, `SegmentMinPlan` and `SegmentProdPlan` take `f16`
and `bf16`; half types accumulate in `f32`. New device test: `segment_sorted_half.rs`.
The five `UnsortedSegment*Plan`s take them too; they accumulate in an `f32` workspace (see `workspace_size()`),
and an empty max / min segment is -inf / +inf. New device test: `segment_unsorted_half.rs`.
The ten segment backward plans (sorted and unsorted sum, mean, max, min, prod) take them as well; mean and prod
compute in `f32` and round once. New device test: `segment_backward_half.rs`.
The device-test workflow sets `NVCC_APPEND_FLAGS` for now so nvcc builds on the runner.
Dependency: `serde` 1.0.230.

## 0.1.0-alpha.261 - 2026-12-09

`xtask test-gpu` now prints the baseline file and commit it compared skip counts against, or that no baseline was found, so a quiet log no longer looks like a comparison that ran (S21). Verified: `cargo test -p xtask baseline` (1 passed).

## 0.1.0-alpha.260 - 2026-12-08

ROADMAP E3: `EmbeddingBackwardPlan`, `EmbeddingBagBackwardPlan` and `EmbeddingBagMaxBackwardPlan` take `f16` and `bf16`
(32-bit CAS atomic add; `i32` and `i64` indices where the plan is generic over them). New device tests:
`embedding_backward_half.rs`, and `adaptive_pool_half.rs` (the adaptive pools already took both types).
ROADMAP status: S18, S2, E4 and E4b marked done, S20 marked built with its done-when still unobserved.

## 0.1.0-alpha.259 - 2026-12-08

`CONTRIBUTING.md` told contributors to `#[ignore]` GPU tests and `docs/DEVICE-TESTS.md` said the device lane was not running; both corrected. ROADMAP E0b and SA-38 are marked done. `mamba1_block_smoke` and `mamba2_block_smoke` assert the SSM output itself is non-zero, not only the residual sum (ROADMAP SA-17 pass 4).

Also: a device test pins logsumexp and max/min backward on infinite and NaN rows (ROADMAP E0d), run on the RTX 4070 (driver 621.47), 4 passed. The Mamba block tests ran on the same driver, 2 passed. No library behaviour change.

## 0.1.0-alpha.258 - 2026-12-07

`ReducePlan` `Sum`, `Mean` and `Norm2` kept the running total of an f16 / bf16 reduction in the element type (ROADMAP E0d). On
the device (RTX 4070 Laptop, driver 621.47) an f16 `Mean` or `Norm2` of 300s returned `inf`, and where one thread folds the whole
row (a non-contiguous reduce axis) a bf16 `Sum` of 4992 ones returned 256. The accumulator is now f32, narrowed once at the end,
so numerics change for these dtypes. NaN and +-inf inputs already behaved as IEEE. f32 and f64 are unchanged.
Test: `reduce_mean_norm2_var_nan.rs`, which failed on f16 and bf16 before the fix.

## 0.1.0-alpha.257 - 2026-12-07

ROADMAP E4b, backward half: `GatherBackwardPlan` and `IndexSelectBackwardPlan` gain `run_checked`, which takes a device `u32` that the kernel adds one to for every cell it skips because its index is out of range; read it with `IndexBoundsPlan::check`. New `baracuda_kernels_{gather,index_select}_backward_*_checked_run` symbols (16); the existing symbols and `run` behave as before.

`scripts/gpu-run.ps1` (v5) keeps its holder lockfile and `gpu-run.log` in `%ProgramData%\gpu-run`, opened to
Authenticated Users, instead of the per-account `%TEMP%`, so a waiting CI step can name the lane that holds the lock
(ROADMAP S20). If that directory cannot be written, it says so and falls back to `%TEMP%`. The mutex name and
`gpu-run-mutex.ps1` are unchanged. Single-account tested.

The "skips ROSE" flag (ROADMAP S21) never fired in CI: nothing set `BARACUDA_PREVIOUS_RESULTS`. `xtask test-gpu` now takes `BARACUDA_PREVIOUS_RESULTS_DIR` (replacing it), compares each results file with the last passing record of the same name and then keeps the new one; `device-tests.yml` sets it for runs of main. A failed run does not replace the baseline. Test: `the_baseline_survives_a_failed_run_and_flags_the_next_rise`. The proposed job split is declined (one runner). The workflow step is not verified until a device run of main has executed it twice.

`Cargo.lock` takes `serde_json` 1.0.157 (RUSTSEC-2026-0649 and -0650).

## 0.1.0-alpha.256 - 2026-12-06

ROADMAP E4b, slices 1-3: `IndexSelectPlan`, `GatherPlan`, `ScatterAddPlan`, `ScatterPlan` and `IndexAddPlan` gain `run_checked`, which takes a device `u32` that the kernel adds one to for every
cell it skips because its index is out of range; read it with `IndexBoundsPlan::check`. New
`baracuda_kernels_{index_select,gather,scatter_add,scatter,index_add}_*_checked_run` symbols; the existing symbols and `run` behave as before. The backward plans (gather, index_select) still skip silently.

## 0.1.0-alpha.255 - 2026-12-05

ROADMAP S19: new `baracuda-cuda-sys` feature `gpu-run-guard`, turned on by `baracuda-runtime/device-tests`, makes the Runtime loader panic unless `GPU_RUN_HELD=1` (set by `gpu-run`) or `BARACUDA_ALLOW_UNGATED_GPU=1`. Builds without that feature are unchanged.

## 0.1.0-alpha.254 - 2026-12-05

`unpopped`, `unpopped-vocab`, `unpopped-convert` and the test-only `unpopped-cpu-c` move to `~0.75.2`, whose checker admits `F16` / `Bf16` values in a `Collective`. `Cuda::lower_kernel` now lowers them at subgroup scope: `Shuffle` and `Broadcast` move the raw 16 bits (NaN payloads kept), and `Reduce` and `Scan` with `Sum`, `Prod`, `Max` and `Min` round each fold step to the value type; `Max` / `Min` propagate NaN. As for the other float types, `Sum` and `Prod` fold in a different order from the oracle's left-to-right fold. Half arithmetic outside a collective stays declined. Verified: `tests/half_values.rs` against `unpopped`'s oracle, 768 copy and lane-move results bit for bit and 4608 fold results (data with exact partial results; NaN equals NaN, `-0` equals `+0`), RTX 4070 Laptop (sm_89), driver 621.47; a mutant with a wrong half `Max` identity fails it.

## 0.1.0-alpha.253 - 2026-12-05

`baracuda-cuda-emit` 0.75.1. `Cuda::lower_kernel` now lowers `F16` and `Bf16` buffers (`__half`, `__nv_bfloat16`, with `cuda_fp16.h` / `cuda_bf16.h`) and
locals: a value is loaded, held and stored. Its arithmetic and comparisons are declined by name; scalar parameters and
arrays of these types stay declined. A collective on a half value is refused by unpopped's checker
(`CollectiveUnsupported`, unpopped 0.69), so the half part of ROADMAP S13 waits on Unpopped. Verified: `tests/half_values.rs`,
device copy of both types against `unpopped`'s oracle, 128 lane bit patterns (zeros, infinities, NaN payloads), RTX 4070
(sm_89), driver 621.47.

## 0.1.0-alpha.252 - 2026-12-05

`unpopped`, `unpopped-vocab` and `unpopped-convert` move to `~0.75.0`, `fireline-grammar`, `fireline-synth` and `fireline-announce` to `~0.19.0`, and the test-only `unpopped-cpu-c` and `fishstringer-slang-*` to `~0.75.0` and `~0.21.0`. `baracuda-cuda-emit`, `-parse` and `-seam` become 0.75.0. Breaking because the `unpopped-vocab` and FireLine types are in the public interface. `unpopped-convert` 0.75 declares Rust 1.90, so `baracuda-cuda-parse` and the `convert` feature of `baracuda-cuda-emit` need at least that; `baracuda-cuda-emit` with default features was checked on 1.88. Integer literals are `i128` upstream; the emitter still lowers `I32`, `U32` and `I64` literals only and declines the rest by name. `Stmt::SetPtr` (pointer values, new in unpopped 0.70) is declined by name. The other statement forms the checker admits since 0.69 are not newly lowered. Verified: `cargo gpu-test -p baracuda-cuda-emit --all-features` on an RTX 4070 Laptop GPU, driver 621.47 (523 exercised, 2 declared skips needing an NVRTC that targets sm_61, 0 failed).

## 0.1.0-alpha.251 - 2026-12-04

`unpopped`, `unpopped-vocab` and `unpopped-convert` move to `~0.69.1`, `fireline-grammar`, `fireline-synth` and `fireline-announce` to `~0.17.0`, and the test-only `unpopped-cpu-c` and `fishstringer-slang-*` to `~0.69.1` and `~0.19.0`. `baracuda-cuda-emit`, `-parse` and `-seam` become 0.69.0. Breaking because the `unpopped-vocab` and FireLine types are in the public interface. The `src` trees of the three FireLine crates are identical to 0.16.0. No Baracuda emitter source changed. Verified: `cargo gpu-test -p baracuda-cuda-emit --features device-tests` (478 passed, 0 failed, 0 skipped).

## 0.1.0-alpha.250 - 2026-12-03

`unpopped`, `unpopped-vocab` and `unpopped-convert` move to `~0.68.1`, `fireline-grammar` and `fireline-synth` to `~0.16.0`, and the test-only `unpopped-cpu-c` and `fishstringer-slang-*` to `~0.68.1` and `~0.18.1`. `baracuda-seam` takes `fireline-announce` `~0.16.0` (its sources are identical to 0.14.3, so the handshake wire is unchanged). No emitter source changed. Unpopped 0.68 adds an approximate cosine (`__cosf` now lifts to a `Qualified` node); the CUDA emitter still declines every `Qualified` node by name.

## 0.1.0-alpha.249 - 2026-12-03

`baracuda_cuda_parse::with_gguf_layouts` (and `gguf_struct_layouts`) state the 11 GGUF `block_*` structs of `baracuda_gguf.cuh` to `LiftContext::with_struct_layout`, with the `sizeof` and `offsetof` of the `nvcc` harness in `docs/gguf-layouts`; a test compares the table with that output. `unpopped-convert` is now required at `~0.67.9`, the first with that method. The walker declines a kernel that writes a buffer it reads through a layout.

## 0.1.0-alpha.248 - 2026-12-03

`Cuda::lower_launch_module` lowers a module's entry kernel with every grid it launches by `Stmt::LaunchGrid` (CUDA dynamic
parallelism, ROADMAP U49, board 539): one `__global__` per launched function and block shape, the child's argument block built from the
parent's. A zero grid extent or a rejected launch traps. The interface states that the source needs relocatable device code linked with
`cudadevrt`. A launched function with a `max_depth` is declined by name. This is for CUDA on NVIDIA only; other targets must decline it by name. Verified: the
emitted sources of the published fixture and of a three-level module compile and device-link with nvcc 13.3 for sm_89; not run on a device.
A `ProxyFence` over `Global`, which the checker admits since unpopped 0.66.10, is declined by name.

## 0.1.0-alpha.247 - 2026-12-02

`baracuda-kernels` plans that create a cuDNN, cuFFT, cuRAND, cuSOLVER or cuBLAS handle lazily now return `Error::Unsupported`, creating nothing, when that creation would happen while the stream is capturing; a plan that already has its handle is not refused. Handle creation outside the plans, the dense GEMM plan and the `baracuda-kernels-sys` facades is not covered. The facades now return status 3 rather than 5 when a creation fails and the stream began capturing after the first query, and the `Error::from_kernel_status(3)` message no longer carries a run of literal spaces.

**Affected earlier versions.** In published `baracuda-kernels-sys` versions, a cuBLAS (dense GEMM), cuDNN (convolution, pooling), cuSOLVER, cuRAND or cuFFT facade call made inside `Stream::capture` that had to create a handle or plan ends the process with an access violation (`0xC0000005`) instead of returning an error. All 24 versions that were not yanked when measured, `0.1.0-alpha.80` through `0.1.0-alpha.242`, are affected (RTX 4070, Windows driver 32.0.16.2140). Earlier versions were already yanked and were not measured. The same calls made outside a capture, and dense GEMM inside a capture with a handle already pooled, returned success.

Fixed in stages: dense GEMM is refused with a typed error from `0.1.0-alpha.245`; the cuDNN, cuSOLVER, cuRAND and cuFFT facades from `0.1.0-alpha.246`; the `baracuda-kernels` plans from `0.1.0-alpha.247`. The affected-version measurement covered the facades, not the plans. Handle creation anywhere else is not covered. Limit: the cuSOLVER `*_workspace_size` functions take no stream and check only the default stream, so call them before the capture.

Use `0.1.0-alpha.247` or later, and create handles and plans before beginning a capture. No version is yanked for this: the affected versions work outside a capture.

## 0.1.0-alpha.246 - 2026-12-02

Facade calls into cuDNN (convolution, pooling), cuSOLVER, cuRAND and cuFFT made inside `Stream::capture` with no handle or plan yet created now return `Error::Unsupported`; create the handle or plan before beginning the capture. The typed plans report this through their existing status-3 arm, with its generic "unsupported configuration" message. New `Error::from_kernel_status` maps status 3 to `Error::Unsupported` with a message naming the remedy; the plan sites call it only in their catch-all arm, so that message does not yet reach a plan caller.

## 0.1.0-alpha.245 - 2026-12-02

The dense GEMM handle pool now gives a slot back when its context is dropped (the pool has 8 slots), so a process that creates and drops many contexts no longer falls onto the slow create/destroy path after the eighth. New read-only `baracuda_kernels::gemm::dense_gemm_pool_reclaimed()`. Contexts destroyed any other way keep their slot, as before.

## 0.1.0-alpha.244 - 2026-12-01

`gemm_dense_pool_threshold` now runs each prior-context count (7, 8, 9) in its own child process when `BARACUDA_PRIOR_CTX` is unset, so the device-test job runs it without an environment variable. Setting the variable still runs a single count in-process. Test-only.

## 0.1.0-alpha.243 - 2026-11-29

Facade calls made inside `Stream::capture` with no pooled handle now return `Error::Unsupported`.

## 0.1.0-alpha.242 - 2026-11-28

Release of a user object whose last reference was already released could double-release: found by a crash at process exit in the device tests. `baracuda_driver::user_object::UserObject` and `baracuda_runtime::user_object::UserObject` now own exactly one reference, as a type-level guarantee: the handle is an `Option` that `release` and `Drop` both `take`, `release(self)` consumes the value (a second `release` does not compile, E0382), and `Drop` gives back only a reference the value still owns. Changed API (all in both crates): `UserObject::new(destroy)` loses its `initial_refcount` argument (the value owns the one initial reference); `UserObject::retain(&self, count)` and `release(&self, count)` are replaced by `duplicate(&self) -> Result<UserObject>` (another owning value) and `release(self)`; `Graph::retain_user_object(&self, object, count)` loses its `flags` argument (flags 0 only: the driver's MOVE flag hands the caller's reference to the graph, which a `UserObject` that gives its reference back in `Drop` cannot express); `Graph::release_user_object` is now `unsafe fn` (the graph's own reference count is the driver's: giving back more than the graph holds releases someone else's references). Not confirmed as the cause of the crash: no deterministic reproduction exists (the driver answered `Ok` to repeated releases of a destroyed object and 2000 repeated create/retain/release/drop-graph/drop cycles in one process survived); the code-level trace is in the PR. Verified: the `wave22_smoke` (driver) and `wave2_smoke` (runtime) device tests pass through `gpu-run` with the new shape, plus two new driver device tests (`duplicate` keeps the object alive until the last value is gone; `release` and `Drop` each give back exactly one reference), and a `compile_fail` doctest on `release` in each crate (checked by hand to fail with E0382, since stable rustdoc does not check the code).

**BREAKING**: take unpopped 0.66, fireline 0.14.3, fishstringer 0.16 (emit/parse/seam crates 0.66.0; `cfamily::binary_f32/_f64` return `Result`). `baracuda-cuda-emit`, `baracuda-cuda-parse` and `baracuda-cuda-seam` move to 0.66.0 (the one-version exception: they track the Unpopped minor they work with); pins are `unpopped`, `unpopped-vocab`, `unpopped-convert` and `unpopped-cpu-c` `~0.66.0`, `fireline-synth` and `fireline-grammar` `~0.14.3`, `fishstringer-slang-emit` and `-parse` `~0.16.0`, and the same `unpopped` pins in `tools/kiss-ref-diff`. Unpopped 0.66.0 (see its CHANGELOG.md) made `unpopped::cfamily::binary_f32` and `binary_f64` return `Result<String, SpellError>` (they panicked on an integer-only operation), added 22 CUDA libm members (`UnaryOp`: `Erfinv`, `Erfcinv`, `Erfcx`, `Normcdf`, `Normcdfinv`, `Tgamma`, `Sinpi`, `Cospi`, `J0`, `J1`, `Y0`, `Y1`, `CylBesselI0`, `CylBesselI1`, `RoundAway`; `BinaryOp`: `Hypot`, `Rhypot`, `Ldexp`, `RemIeee`, `Fdim`, `Jn`, `Yn`) and `Stmt::ScheduleHint`. The emitter's binary spelling sites (ten plan-path sites and `cuda_binary`: f32, f64, and the f16/bf16 promote-and-demote arms) map the typed error to a `Decline::UnsupportedDtypeForOp` naming the op and dtype, as the unary sites do since 0.65. The 22 libm members are declined by name (never a panic, and never a spelling `cfamily` happens to have for the C99 ones: lowering them is a later row), in one table test over all 22 at every float dtype and both bit-move flags. `Stmt::ScheduleHint` is ignored and never lowered (the IR says ignoring it is always correct): the emitted source is byte-equal with and without it, for both hint kinds, at the start, middle and end of a body, with a lowered statement as the control. Every binary spelling that did not panic before is byte-equal: a 432-line corpus (24 ops x 9 dtypes x both bit-move flags) generated by the same function against origin/main b4f00f93 (unpopped 0.65.1) is compared line by line (206 compared; the 226 lines where 0.65 panicked are skipped, and no float binary spelling panics now); the unary corpus of the 0.65 take still holds on 0.66. One test that asserted the old panic (`int_only_op_at_float_is_refused_by_the_emitter_backstop`) now asserts the typed refusal. One-copy check: `cargo tree --locked -i unpopped-vocab` shows 0.66.0 only in the workspace and in `tools/kiss-ref-diff`, and `cargo tree -d` from a resolve with no lockfile lists no `unpopped*`, `fireline*` or `fishstringer*` crate twice (the only rows are `baracuda-build` and `baracuda-types`, the same workspace version under two feature sets, identical on main). The 1.88 MSRV build of the six declared crates passes; `fishstringer-slang-parse` 0.16 declares Rust 1.90 and is a test-only dependency, which the MSRV job does not build. Runtime UNCHANGED: no device change is claimed, and the device tests were not run for this take.

The 0.66 take (emit/parse/seam 0.66.0) shipped in this publish; its fragment was folded late.

## 0.1.0-alpha.241 - 2026-11-28

The "Device tests (self-hosted)" workflow keeps one run per pushed commit instead of one waiting run for all of them (concurrency group `device-tests-<sha>` for a push, `device-tests-nightly` for the schedule, the run id for a manual dispatch; `cancel-in-progress` stays false). Before, each push cancelled the previous push's run while it was still waiting, so while the scheduled run held the single runner no merge's run ever started: of the last 25 runs of the workflow (read 2026-11-28 ~19:20Z), 19 push runs ended `cancelled` (17 of the 19 push runs of 2026-11-27, 2 of the 3 of 2026-11-28; the third was still pending) and only 2 push runs succeeded. The device job is unchanged and still required as before. Cost: the queue now holds every push since the last run started (19 deep on 2026-11-26 when there was no group at all); the per-run recompile (about 6 h, mostly cold nvcc) is a separate runner change (sccache or a persistent target directory), not this PR.

`baracuda-cuda-emit`, `baracuda-cuda-parse` and `baracuda-cuda-seam` move to 0.65.0 (the one-version exception: they track the Unpopped minor they work with); pins are `unpopped`, `unpopped-vocab`, `unpopped-convert` and `unpopped-cpu-c` `~0.65.1`, `fireline-synth` and `fireline-grammar` `~0.14.2`, `fishstringer-slang-emit` and `-parse` `~0.15.0`, and the same `unpopped` pins in `tools/kiss-ref-diff`. Unpopped 0.65.0 made `unpopped::cfamily::unary_f32` and `unary_f64` return `Result<String, SpellError>` (they panicked on `Popc`, `Clz` and `Brev` applied to a float; see the 0.65.0 entry of Unpopped's CHANGELOG.md). The emitter's two wrappers return the `Result`, and every one of the ten plan-path spelling sites plus `cuda_unary` (f32, f64, and the f16/bf16 promote-and-demote arms) maps `SpellError::IntegerBitOp(op)` to a `Decline::UnsupportedDtypeForOp` naming the op and the dtype. A real plan never reaches that mapping: `Cuda::lower` already declines these ops by name up front, so it is a backstop. Every other op spells exactly as before: a 390-line corpus (39 float ops x 5 dtypes x both bit-move flags) generated by the same function against origin/main edb26d45 (unpopped 0.64.3) is compared byte for byte, and a mutation of the `rsqrt` spelling is caught by it (line 41). The "PANIC" doc comments in `cuda.rs` and `tests/contract.rs` now say what happens. One-copy check: `cargo tree -i unpopped-vocab` shows 0.65.1 only, and `cargo tree -d` from a resolve with no lockfile lists no `unpopped*`, `fireline*` or `fishstringer*` crate twice (the only rows are `baracuda-build` and `baracuda-types`, the same workspace version listed under two feature sets, identical on main). The 1.88 MSRV build of the six declared crates passes; `fishstringer-slang-parse` 0.15 declares Rust 1.90 and is a test-only dependency of `baracuda-cuda-emit` and `baracuda-cuda-parse`, which the MSRV job does not build. Also: the `#[allow(clippy::too_many_arguments)]` on the private `tcgen05_mma` helper now carries a `reason`.

## 0.1.0-alpha.240 - 2026-11-28

`baracuda-cuda-emit` lowers `Stmt::Tcgen05Mma` for K-major, unswizzled `Canonical` operands of `F16` or `Bf16`, an `F32` accumulator, `m = 128` and `n` a multiple of 16 from 16 to 256 (PTX ISA 9.5 Table 50), with optional negation of `A` and `B`. The 64-bit shared-memory matrix descriptors (9.7.18.4.1: address >> 4 in bits 0-13, LBO >> 4 in 16-29, SBO >> 4 in 32-45, the fixed pattern 0b001 in 46-48, no swizzle) and the 32-bit instruction descriptor (9.7.18.4.2, Table 53: dtype, atype, btype, negate, N >> 3, M >> 4) are built from the IR; `D` is the allocation's tensor-memory address plus `d_col`; `scale_d` becomes the `enable-input-d` predicate. A `Shared` allocation of `F16` or `Bf16` is declared as raw `unsigned short` bits, 128-byte aligned; an ordinary load or store of its elements stays refused. Refused by name, not built: `m = 64` or a non-zero `d_lane`, an `F16` accumulator, a `B` type that differs from `A`, MN-major, a swizzle, `RowMajor` (the oracle's layout), any other input type. No sparsity, `.ws`, collector, `cta_group::2`, `[a-tmem]` or block-scaled form is emitted. Verified: the descriptor words are recomputed in the test from the ISA's bit positions; NVRTC for `sm_100a` and `ptxas -arch=sm_100a` accept n = 16, 64 and 256 (bf16 and f16, negated); a corrupted `.kind` is rejected by that pipeline ("Unknown modifier '.kind::f17'"). RUNTIME UNVERIFIED on hardware (no sm_100 device on the lane's box). Side effect: the published `Wgmma` fixture now reaches the emitter's own `Wgmma` arm instead of failing on the 16-bit allocation spelling (still refused by name).

## 0.1.0-alpha.239 - 2026-11-28

`require_optional!` returns early on an absent library, so cargo counts that test as passed: `skipped_declared` is a subset of `passed`, and run 46009378976's 3299 passed meant at most 3249 exercised. `xtask test-gpu` now writes `exercised` to the record (`passed` and `skipped_declared` stay) and prints `N passed = E exercised + S declared skips`; with `BARACUDA_PREVIOUS_RESULTS` set to an earlier record, a reason whose skip count rose is printed and added to the job summary. Tests pin the arithmetic (shown red with `exercised = passed`) and the rising flag (shown red with `>=`). ROADMAP S21 records the measurement and the open split question. CI device run queued, not claimed. Publishes: whole workspace.

## 0.1.0-alpha.238 - 2026-11-28

Supersedes the 0.62 and 0.63 takes above (neither was published): the pins move to `unpopped* ~0.64.0` (lock 0.64.3), `fireline-* ~0.14` (lock 0.14.1) and `fishstringer-slang-* ~0.14.0`, and the emit, parse and seam crates to 0.64.0 (the emitter version follows the Unpopped it works with). Breaking for consumers of those crates, as before. Unpopped 0.64 adds `Stmt::Assume` (a per-thread value fact, `tl.assume` / `multiple_of`): the emitter OMITS it, which the IR permits, and a test pins that the emitted source of the rest of the kernel is byte-equal with and without it (shown red first: with the arm removed the kernel is declined). No PTX lowering of the fact is claimed. One copy of `unpopped-vocab`: `cargo tree --locked -i unpopped-vocab` prints one line (0.64.3) in the workspace and in `tools/kiss-ref-diff`, and `cargo tree --locked -d` lists no `unpopped*` duplicate. CI device run queued, not claimed. Publishes: whole workspace.

## 0.1.0-alpha.237 - 2026-11-27

Supersedes the 0.62 take above: before it published, unpopped 0.63.5, `fireline-*` 0.14 and `fishstringer-slang-*` 0.13 went live, so the pins move to `unpopped* ~0.63.0` (lock 0.63.5), `fireline-* ~0.14` and `fishstringer-slang-* ~0.13`, and the emit, parse and seam crates to 0.63.0 (the emitter version follows the Unpopped it works with). Breaking for consumers of those crates, as before. The Tile and wide-integer declines described above are in this take. Lock moves were targeted (`cargo update -p`), no unrelated bumps. One copy of `unpopped-vocab`: `cargo tree --locked -i unpopped-vocab` prints one line in the workspace and in `tools/kiss-ref-diff`. No `Numerics { .. }` struct literal in baracuda's crates (the field added in 0.63 does not reach us). CI device run queued, not claimed. Publishes: whole workspace.

## 0.1.0-alpha.236 - 2026-11-27

**Superseded before publish by alpha.237** (the unpopped 0.63 take: unpopped ~0.63.0, fireline ~0.14, fishstringer ~0.13, emit/parse/seam 0.63.0).

The unpopped family pins move to `~0.62.0`, `fireline-*` to `~0.13`, and the emit, parse and seam crates to 0.62.0 (the emitter version follows the Unpopped it works with). Unpopped 0.62 adds the opaque tile statements (`TileLoad`, `TileMma`, `TileFill`, `TileStore`) and `MemorySpace::Tile`; the CUDA backend declines a `Tile` allocation by name and the statements are not lowered (ROADMAP B1 hold; no clearance implied). The published-fixture census pins the four new refusals. Verified: `cargo test -p baracuda-cuda-emit` passes (the `the_seven_new_element_rows` test now also covers a row the 0.62 checker admits), MSRV 1.88 build of the emit crate, one `unpopped-vocab` in the workspace and in `tools/kiss-ref-diff`. CI device run queued, not claimed. Publishes: whole workspace. The emitter now also refuses, by name and before emitting, a kernel whose compute type has no CUDA spelling or that declares a local of a type it does not compute (the wide integers `I128`/`U128`/`I256`/`U256`, which the 0.62 checker computes; an unread wide local used to emit an empty kernel). Lowering wide integers stays held (ROADMAP S14).

## 0.1.0-alpha.235 - 2026-11-27

`baracuda-cuda-emit` (kernel layer) lowers three prerequisites and the statement that needed them. A `Private` allocation is a per-thread register array (`pv<i>`). A subgroup launch is lowered when the requested range contains 32, the size of an NVIDIA warp, on a block of whole warps (a range without 32, a cluster launch and a multi-device launch are still refused by name; `Collective`, which assumed the warp, now lowers from the published fixture too). `Tcgen05Ld` (32x32b, 1 to 128 columns, a power of two, `.cta_group` not involved) lowers to `tcgen05.ld.sync.aligned.32x32b.x<N>.b32` followed by `tcgen05.wait::ld.sync.aligned`, with the lane quadrant `32 * (warp % 4)` in bits 31:16 of the tensor-memory address (PTX ISA 9.5 9.7.18.8.3) and the registers converted to the allocation's element type. An `mbarrier` object may now be a `U64` allocation (spelled `unsigned long long`, for allocations only), which is what the published `unpopped::fixtures` declare: the plain `mbarrier` statements and `Tcgen05Commit` lowered only an `I64` barrier before, so their published fixtures were refused as "has no CUDA spelling".

Runtime UNVERIFIED on hardware (RTX 4070, no tensor memory): NVRTC for `sm_100a` compiles the load kernels (1, 4, 32 and 128 columns) and `ptxas -arch=sm_100a` accepts the PTX; a corrupted shape qualifier is rejected by ptxas ("Parsing error near '.x1'") and fails the text test, so the tests can fail. No claim beyond what ptxas accepted. `tests/fixtures_decline.rs` pins the set of statements the CUDA backend refuses from the published fixtures: it changes accordingly (`Collective`, `MbarInit`, `MbarArrive`, `MbarWait`, `Tcgen05Commit`, `Tcgen05Alloc`, `Tcgen05Dealloc`, `Tcgen05RelinquishPermit` and `Tcgen05Ld` lower; `MbarCompleteTx` and `CopyBulk` are refused at their statement arm; the warpgroup and matrix statements stop at an element type with no CUDA spelling). `Tcgen05Mma` is still refused (S12a-5: its descriptors are unread). ROADMAP S12 records S12a-4 as shipped. The CI device run is queued, not claimed.

## 0.1.0-alpha.234 - 2026-11-27

Stacked on the plain `mbarrier` statements (S12a-2). `Tcgen05Commit` as the IR spells it, one `bar` on a `Shared` allocation of 64-bit elements with no multicast and no `ctaMask`, lowers to `tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [bar]` (the barrier's shared address, which is part of the `shared::cluster` window), with the `sm_100a` `#error` guard and interface requirement of the other tcgen05 statements. Runtime UNVERIFIED on hardware (RTX 4070, no tensor memory): NVRTC for `sm_100a` compiles an alloc / barrier init / commit / relinquish / dealloc kernel and `ptxas -arch=sm_100a` accepts the PTX; a corrupted mnemonic is rejected by ptxas ("Unknown field '.cta_group::1'", the text test fails too), so the test can fail; no claim beyond what ptxas accepted. The multicast form with a `ctaMask` is HELD (ROADMAP S12 (b); pm-kernels 2026-11-27, findings not advice, not a clearance) and not built: a test asserts the source has no `multicast` and no `ctaMask`. `Tcgen05Mma` and `Tcgen05Ld` are still refused. ROADMAP S12 records S12a-3 as shipped. The CI device run is queued, not claimed.

## 0.1.0-alpha.233 - 2026-11-27

A structural guard (ROADMAP S19), after a plain `cargo test --features device-tests` ran device tests without the machine-wide GPU lock twice on 2026-11-27. With the `test-support` feature (a dev-dependency feature, so never in a production build), `baracuda_driver::init()` calls `test_support::require_gpu_run_lock()` once the driver library has loaded and BEFORE `cuInit`, and panics unless `GPU_RUN_HELD` is `1` (`scripts/gpu-run.ps1` exports it into its child, so every binary launched by `cargo gpu-test` and the CI device job has it) or `BARACUDA_ALLOW_UNGATED_GPU=1` (a machine with no other user of the GPU). The refusal does not touch the device, and a machine with no CUDA driver library fails in `init()` before it, so hosted CI and a laptop without NVIDIA are unchanged. Measured on the RTX 4070: the same `exclusive_scans` test binary, bare with `GPU_RUN_HELD` unset, fails 2 of 2 device tests in 0.00 s with a message naming `gpu-run`; through `gpu-run` 2 of 2 pass. New test `gpu_run_guard.rs` in `baracuda-driver` (a child process without the marker is refused and names `gpu-run`; with the marker it gets through `init()`, run only from a parent that itself holds the lock) and a unit test of the marker rule. NOT covered: device tests that never call `baracuda_driver::init` (the cudart-based `baracuda-runtime` tests, 9 files); the row records it as open. `docs/DEVICE-TESTS.md` documents the guard. The CI device run is queued, not claimed.

ROADMAP S20 records, as a row and not built, that `gpu-run`'s lockfile and log are per account (the CI runner's holder shows blank to a lane and a lane's to CI) with the measurement behind it (the CI job does take `Global\gpu-run`; 354 samples at about 18:40Z never found the mutex open) and a proposal to move them to `C:\ProgramData\gpu-run`.

## 0.1.0-alpha.232 - 2026-11-27

`baracuda-cuda-emit` lowers the unpopped IR's plain `mbarrier` statements on a `Shared` allocation of 64-bit elements (`I64` in this emitter's table): `MbarInit` to `mbarrier.init.shared::cta.b64`, `MbarArrive` without a transaction count to `mbarrier.arrive.shared::cta.b64` (the sm_80 spelling, no `.sem` or `.scope`: the default release at CTA scope, the default arrival count, no `ctaMask`) and `MbarWait` to a loop of `mbarrier.test_wait.parity.shared::cta.b64` (the labels are scoped in braces so a kernel may wait more than once). The source carries an `#error` guard below sm_80 and the interface requires `mbarrier (sm_80 or newer)`. An `MbarArrive` with a transaction count (`mbarrier.arrive.expect_tx`) and `MbarCompleteTx` are refused by name; the forms ROADMAP S12 holds (an arrive with an explicit count or a `ctaMask`, an `expect_tx` multicast; pm-kernels 2026-11-27, findings not advice, not a clearance) are not built.

Measured on the device (RTX 4070, sm_89, through `gpu-run`): a kernel in which warp 0 runs a 20000-step dependent chain, stores its final value and arrives while warp 1 waits and reads it matches unpopped's oracle and the spec over 20 launches. Two mutants fail it: the wait that does not loop (device != spec) and an init count of 1 (the launch fails). Two weaker test designs did NOT catch the no-wait mutant and were replaced: a handshake through the same waits, and a spin loop the compiler could drop or move after the arrival; the data is now the chain's final value, so no reordering can hide the missing wait. The same source for sm_75 is refused by the guard. New test file `mbarrier.rs`; ROADMAP S12 records S12a-1 and S12a-2 as shipped. The CI device run is queued, not claimed.

## 0.1.0-alpha.231 - 2026-11-27

Lockfile only (`Cargo.lock`, `tools/kiss-ref-diff/Cargo.lock`), no `Cargo.toml` change: every requirement already admits the latest version, found by listing the 33 direct external dependencies against crates.io's latest stable (2026-11-27). Behind and now updated: `unpopped`, `unpopped-vocab`, `unpopped-convert`, `unpopped-cpu-c` 0.61.0 to 0.61.2, `cc` 1.11.3 to 1.12.0 (and `find-msvc-tools` 0.1.15 to 0.1.16), `sha2` 0.11.1 to 0.11.2, `tree-sitter` 0.27.1 to 0.27.2; in `tools/kiss-ref-diff`: `unpopped`, `unpopped-vocab` 0.61.2, `libloading` 0.9.0 to 0.9.1, `syn` 3.0.9 to 3.0.10. One copy of `unpopped-vocab` in each lock (`cargo tree --locked -i unpopped-vocab`: one line). The driver-free suite (`baracuda-cuda-emit`, `-vocab`, `-parse`, `-seam`, `baracuda-bench-stats`) passes and `clippy --workspace --tests -D warnings` is clean on the updated lock. `float8` is at its latest (0.7.0) and baracuda's lock has no `rand` at all (float8's `rand` is optional, behind its `rand_distr` feature, which baracuda does not enable). The CI device run is queued, not claimed.

## 0.1.0-alpha.230 - 2026-11-27

`baracuda-cuda-emit` lowers the unpopped IR's tensor-memory management statements. A `Tensor` allocation becomes the 32-bit tensor-memory address that `tcgen05.alloc` writes, kept in one `__shared__ unsigned int` word (not an array: an ordinary access is still refused); `Tcgen05Alloc`, `Tcgen05RelinquishPermit` and `Tcgen05Dealloc` lower to `tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32`, `tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned` and `tcgen05.dealloc.cta_group::1.sync.aligned.b32` (PTX ISA 9.5 9.7.18.7.1). The source carries an `#error` guard for an older `__CUDA_ARCH__` and the interface requires `tcgen05 (sm_100a or newer)`; the emitter's backstop refuses by name a column count that is not a power of two in 32..=512 and an allocation that does not hold `128 * ncols` elements.

RUNTIME UNVERIFIED on hardware: the lane's box is an RTX 4070 (sm_89) with no tensor memory. Checked: the emitted text; NVRTC for `sm_100a` compiles the source and `ptxas -arch=sm_100a` accepts the PTX (a mutant that corrupts the mnemonic is rejected by ptxas, "Unknown field '.cta_group::1'", so the test can fail); the same source for `sm_89` is refused by the arch guard. That is no claim beyond what ptxas accepted. Not lowered, and not built: `Tcgen05Mma`, `Tcgen05Ld` and `Tcgen05Commit` (S12a-3 to S12a-5; the emitter also refuses a subgroup launch, which `Tcgen05Ld` needs, so that comes first), and the forms ROADMAP S12 holds (a commit multicast with a `ctaMask`, an `mbarrier` arrive with a count or a mask, an `expect_tx` multicast; pm-kernels 2026-11-27, findings not advice, not a clearance). The `unlowered_statements.rs` tests that asserted these statements and allocations were refused now assert they lower (and that `Tcgen05Ld` is still refused by the emitter). New test file `tcgen05_alloc.rs`. The CI device run is queued, not claimed.

## 0.1.0-alpha.229 - 2026-11-27

Docs only. ROADMAP S12 (the `tcgen05` family) replaces its "UNREAD: possible hold" text with the result of reading the PTX ISA 9.5 public PDF (pm-kernels' local copy; section and page cited, no text copied beyond short identifiers) and the PM's scoping of the hold. HELD, not built: `tcgen05.commit` with `.multicast::cluster` and a `ctaMask`, `mbarrier.arrive` with an explicit `count` and/or a `ctaMask`, `mbarrier.expect_tx` with `.multicast::cluster::32b` and a `ctaMask`. UNHELD and unblocked: the IR statements as they exist (alloc / dealloc / relinquish with `.cta_group::1`, mma, ld / st / wait / fence, cp, shift, `mbarrier.init`, `try_wait`, a plain `arrive`, and `Tcgen05Commit` as the IR spells it, one `bar` and no mask), in slices S12a-1 to S12a-5 (allocations; the mbarrier statements; commit; ld; mma, which needs the descriptor sections still unread), each validated by ptxas for `sm_100a` only and runtime unverified. The CI device run is queued, not claimed.

## 0.1.0-alpha.228 - 2026-11-27

ROADMAP S13. The `Subgroup`-scope `Collective` lowering in `baracuda-cuda-emit` (`kernel.rs`) refused a float `Max` / `Min` collective (its NaN behaviour was not pinned down) and every `Prod`. It now lowers both, for `Reduce` and for `Scan` (inclusive and exclusive): a float `Max` / `Min` folds per lane with a NaN test (a NaN operand is the result, else the larger or smaller; the oracle's rule that a NaN anywhere in the fold gives NaN; no vote and no extra collective; `-0.0` and `+0.0` compare equal so a signed zero is not pinned), and lane 0 of an exclusive scan is `-inf` for `Max` and `+inf` for `Min`, spelled by bit pattern (`__int_as_float`, `__longlong_as_double`); `Prod` is `*` on a float and an unsigned integer and wraps through the unsigned type on a signed integer, with lane 0 of an exclusive scan 1. The shuffles are the existing constant full mask `0xffffffffu` of the integer collectives; the IR has no mask operand. Half types are still not lowered.

Measured on the device (RTX 4070, sm_89, through `gpu-run`): 7104 lane results equal across the device, `unpopped::oracle::kernel_launch::run_launch_with_subgroup` and a hand fold, for f32 and f64 x Max, Min, Prod and for i32, i64, u32 `Prod`, each as an inclusive scan, an exclusive scan and a reduce, on NaN-in-each-warp, infinity, ascending, descending, all-equal and wrapping-integer data (the floating `Prod` data are powers of two and signs, so the fold order cannot change a value). Two mutants fail the device test (the NaN test removed from the float fold; the `Prod` identity changed to 0) and the restored code passes. NVRTC compiles all of them for sm_89. `exclusive_scans.rs` replaces its refusal test (those folds now lower); `kernel_lowering.rs` asserts a float `Max` reduce now lowers. ROADMAP S13 records it as shipped, with the open construction question for the PM (does a constant full-mask shuffle name the participants; not decided by the lane), and S12 records "UNREAD: possible hold" for the tcgen05 and mbarrier forms (the PTX sections were not readable). The CI device run is queued, not claimed.

## 0.1.0-alpha.227 - 2026-11-27

Docs only, no workflow change. ROADMAP S18 records, from the forge (`gh run list` on `Device tests (self-hosted)`, 2026-11-27), that `device-tests.yml` keeps one waiting run (`concurrency: group: device-tests, cancel-in-progress: false`) while a run takes many hours (run 45962778727 started about 08:37Z and was still in progress at 15:15Z), so each merge replaces and cancels the only waiting run: a `workflow_dispatch` run (45976870475) was cancelled 2 minutes after it was created, and no run carrying the `--no-fail-fast` flag (alpha.223) had reached a runner by 15:15Z. The row lists options to rank (split the job by crate or binary class with their own concurrency groups; a nightly full run in its own group plus a fast push subset; dispatch only when no merge is pending) and the measurement needed first (per-step wall times of a finished run). The CI device run is queued, not claimed.

## 0.1.0-alpha.226 - 2026-11-27

`fa2_hdim_fanout_smoke` failed intermittently with `bespoke run: KernelInternal(2001)` (2000 + `cudaErrorMissingConfiguration`, the check after the `<<<>>>` launch) in the hdim96 fp16 tests (device run 45928213378, main 09d5431d). Measured on the device, one clock: one test per process 0 of 60 failed, the whole binary `--test-threads=1` 0 of 40, at the default thread count 8 of 40, later 9 of 60 and 7 of 60, every failure `2001`. The Phase 59c lock covered `cudaFuncSetAttribute` only, not the launch. The launchers (`baracuda_flash_sdpa.cuh`: forward, backward dQ, backward dK/dV; `baracuda_flash_sdpa_sm89.cuh`: forward and strided forward) now take `smem_attr_mutex()` before the attribute call and hold it through their launch and the launch check. Result at the default thread count: the fixed binary failed 0 of 60 (unfixed 7 of 60 on that clock), mean wall time of the whole test binary 5544 ms against 5697 ms unfixed (launches are asynchronous: the lock spans the enqueue). A mutant that moves the launch back outside the lock fails again, 13 of 60 with `2001` (unfixed 9 of 60, same clock); the fixed run and the mutant run were not on one clock, because the mutant build overwrote the fixed binary. The mechanism is not isolated beyond that. No API change. ROADMAP S16 (this) and S17 (the runtime capture failures fixed in alpha.224), and S14 records the hold on wide-int carry-flag lowering. The CI device run is queued, not claimed.

## 0.1.0-alpha.225 - 2026-11-27

`baracuda-cuda-emit`, `baracuda-cuda-parse` and `baracuda-cuda-seam` move to 0.61.0 with unpopped 0.61 (`unpopped`, `unpopped-vocab`, `unpopped-convert`, `unpopped-cpu-c` `~0.61.0`), fireline 0.12 (`fireline-grammar`, `-synth`, `-announce` `~0.12`) and fishstringer 0.11 (`fishstringer-slang-emit`, `-parse` `~0.11.0`); `baracuda-cuda-seam`'s `seam_pin` test now pins `~0.12`. One copy of `unpopped-vocab` in both lockfiles: `cargo tree --locked -i unpopped-vocab` prints one line in the workspace (0.61.0) and in `tools/kiss-ref-diff` (0.61.0); with only the four unpopped pins moved, fireline-synth 0.11.0 and fishstringer 0.10.1 kept a second copy (0.60.32).

Unpopped 0.61 adds `UnaryOp::Popc`, `Clz` and `Brev` (integer bit operations). Nothing in this workspace matched `UnaryOp` exhaustively, so it compiles unchanged, but the new ops fell into the existing float arms: `unpopped::cfamily::unary_f32` / `unary_f64` PANIC on them ("refused by the typing gate"). Measured through `try_generate` at 0.61 before the change: `F32` and `F16` Popc/Clz/Brev panicked in `cfamily.rs`; `I32` and `U32` already declined typed ("has no integer lowering"). `Cuda::lower` now declines a plan whose body, extra outputs, reduction stages or epilogues contain one, `LowerError::UnsupportedOp` naming the op, once up front rather than at the dozen sites that reach the float spellers. Not lowered at any dtype today: the emitter does not spell `__popc`, `__clz` or `__brev`, and `clz(0)` and the 64-bit variants are unmeasured here. On the kernel-IR surface the checker already refuses them on a float operand (`TypeError::IntegerOnlyOperand`) and an `I32` operand declines by node (`Unary` is not lowered yet, as for `Neg`).

Tests: `the_integer_bit_ops_decline_by_name_at_every_dtype` (F32, F64, F16, Bf16, I32, U32 x the three ops, a RowReduce epilogue, `Relu` as the positive control; mutant: with the new decline disabled it fails with the cfamily panic "c-family lowering: Popc is an integer bit operation, refused by the typing gate", restored it passes) and `the_integer_bit_ops_on_the_kernel_surface_are_refused_by_name_or_declined` (with `scale()` and `Neg` as controls). The driver-free suite passes on 0.61 (`baracuda-cuda-emit`, `-vocab`, `-parse`, `-seam`, `baracuda-bench-stats`, no GPU). The CI device run is queued, not claimed.

## 0.1.0-alpha.224 - 2026-11-27

Device run 45928213378 (main 09d5431d) failed `wave1_smoke` `capture_mode_enum_also_works` (cudaError 901) and `stream_write_value_32` (906), and a local loop reproduced it: the whole `wave1_smoke` binary at the default thread count failed in 3 of 30 runs, always the capture test (901) plus a different victim each time (`stream_write_value_32`, `graph_exec_update_retargets_output`, `pitched_2d_roundtrip`: 906); with `--test-threads=1`, `--test-threads=2` and the capture test alone, 0 of 30 failed each. Cause (measured by the change below, not read from the driver): the capture ran on `Stream::new()`, a blocking stream, which synchronises with the legacy default stream, so another thread's legacy-stream call during the capture invalidated it. The capture tests (`wave1_smoke` and `runtime_extras_smoke`) now use `Stream::non_blocking()`: on one clock, interleaved, the old binary failed 9 and 11 of 80 (and segfaulted once in each loop) and the fixed one 0 of 80 (an intermediate build, with only the capture change, failed 2 of 80 on a second defect below). Second defect: `explicit_graph_kernel_and_host_nodes` and `stream_launch_host_func` shared one static counter, each resetting it and expecting exactly 1, so the graph test read 2 (`left: 2 right: 1`, twice in 80); it has its own counter now. All 8 runtime test binaries then passed 30 of 30. `Stream::capture` documents the blocking-stream hazard. No behaviour change in the library. The CI device run is queued, not claimed.

## 0.1.0-alpha.223 - 2026-11-27

CI script only, no Rust change. `xtask test-gpu` stops at the first failing test binary unless `--no-fail-fast` is passed (`xtask/src/main.rs:190`, the `keep_going` flag), and none of the 44 `cargo gpu-test` commands in `.github/workflows/device-tests.yml` (34) and `device-tests-kernel-features.yml` (10) passed it. Device run 45928213378 (main 09d5431d, `workflow_dispatch`) ended `failure`: its kernels step exited 101 at `fa2_hdim_fanout_smoke` (`fa2_fanout_hdim96_f16_causal`, `KernelInternal(2001)`), so the 413 ok results of that run were not the whole suite; the test binaries after it did not run in that step. Every step now keeps going after a failing binary and still ends red (the first non-zero exit code is the result), so a red step names every failing binary, not just the first. Verified: `cargo test --no-run --no-fail-fast` is accepted by cargo (the xtask build phase passes the same arguments), both workflow files still parse as YAML, and a count over the two files finds 44 `cargo gpu-test` commands and 0 without the flag. Not verified: a device run with the flag (CI device run queued, not claimed).

## 0.1.0-alpha.222 - 2026-11-27

The `unpopped`, `unpopped-vocab`, `unpopped-convert` and `unpopped-cpu-c` requirements move from `~0.60.1` to `~0.60.32` (root `Cargo.toml`, `baracuda-cuda-emit`, `tools/kiss-ref-diff`), and both lockfiles resolve 0.60.32 (was 0.60.8). One copy of `unpopped-vocab` in each (`cargo tree --locked -i unpopped-vocab` prints one line). Unpopped 0.60.32 makes its oracle trap `DataRace` for a kernel whose named-barrier phases raced, where it previously ran with wrong values; a baracuda differential or oracle test that newly traps names a racy kernel to fix. Measured: the driver-free suite (`baracuda-cuda-emit`, `-vocab`, `-parse`, `-bench-stats`, no GPU) passes unchanged on 0.60.32, none trapping. No Rust source changes. The CI device run is queued, not claimed.

## 0.1.0-alpha.221 - 2026-11-27

`UniquePlan::run` (torch `unique(sorted=True, return_counts=True)`) was a stub: up to 0.1.0-alpha.189 it sorted into the scratch buffer and returned `Ok` without writing `values`, `counts` or `counter`; alpha.191 made it return `Error::Unsupported` (ROADMAP E0b). It now works: each row is sorted ascending (NaN largest, the `SortPlan` order) into `sorted_scratch` and the sorted row is deduplicated by the ordered `unique_consecutive` kernel (which no longer races or writes counts of 1: alpha.211). Per row, `values` holds the distinct values ascending, `counts[k]` the number of occurrences (the run length), and `counter[row]` the true distinct count, which can exceed `max_unique` (the extra values are dropped, cells past the counter are untouched). Every NaN is its own value (NaN != NaN, as torch) and sorts last; `-0.0` and `+0.0` are one value, and the value kept is the first of the run in the stable sort order, which is the first zero in the row (a row starting with `-0.0` keeps `-0.0`). f32, f64 and i32; `row_len <= 1024` (the sort cap; larger rows return `Unsupported`).

Because `UniquePlan` returned nothing useful in every published version (a stub that returned `Ok` with empty output up to alpha.189, then `Unsupported`), this is a new capability, not a fix to a working op; the silent-empty-result defect was fixed by the alpha.191 decline.

Device test `unique_plan` (sm89): basic run-length counts, NaNs each distinct and last (`-inf, 1, 2, inf, NaN, NaN`), signed zeros one value (both signs pinned), a count past `max_unique`, independent rows, an all-equal row, a full 1024-wide row, i32 and f64, zero-width rows. Red on the old plan: `run` returned `Unsupported` (all 7). Uses the ordered `unique_consecutive` kernel (alpha.211). The CI device run is queued, not claimed.

Also in this PR (docs only, no code): ROADMAP rows E2 and E3 (plans with no f16/bf16 path; E3's half-indexing ledger now records alpha.208, .215 and .219 as shipped), E4 and E4b (out-of-range index error flag; slice 1 shipped in alpha.218), S12 (`tcgen05` lowering), S13 (float Max/Min and Prod collectives), S14 (the 7 KISS 0.24.0 element rows) and S15 (FA2 backward NaN-key divergence).

## 0.1.0-alpha.220 - 2026-11-26

Test-only; every probe below passed on the unchanged kernels except ONE measured divergence from torch in the vendored FlashAttention-2 backward (last paragraph), which is pinned by name, not fixed.

**Forward and sort pins.** `ssd_chunk_scan_nan` runs `SsdChunkScanPlan` (f32, f16, bf16) on the device with a NaN in `x`, `B`, `C`, `dt` or `A` and asserts the NaN reaches exactly the outputs the recurrence implies (a column from that step on, every column from that step on, one step only, or the head) and no other batch, head or earlier step. Measured on an RTX 4070 (sm89): 18 of 18 pass on the unchanged kernel, so this row of the NaN sweep needed no fix. `selective_scan_nan` does the same for `SelectiveScanPlan` (u, delta, A, B, C, z; with and without softplus and gating; f32, f16, bf16): 21 of 21 pass on the unchanged kernel. `sort_backward_nan` runs `SortPlan` then `SortBackwardPlan` (f32, f64, ascending and descending) on inputs with two NaNs and both infinities and gradients holding NaN, +inf and -inf: NaN sorts last ascending and first descending, the indices are a permutation, and the backward scatter carries every gradient exactly: 4 of 4 pass on the unchanged kernels. `scan_cummax_nan` now also runs cummax and cummin, forward and backward, in f16 and bf16 (16 of 16 pass on the unchanged kernels).

**Backward pins.** `ssd_chunk_scan_backward_nan` compares `SsdChunkScanBackwardPlan` (f32, f16, bf16) with an f64 reverse-mode oracle of the Mamba-2 recurrence written in plain IEEE arithmetic, over a finite control (positive control: values match) and a NaN in dy, x, B, C, dt and A (batch 2, heads 2, 16 steps): the NaN pattern of dx, dB, dC, ddt and dA matches the oracle cell for cell (for example a NaN in A gives 521 NaN cells in both) and the finite values agree within tolerance. Each NaN probe asserts the oracle really is NaN somewhere, so the comparison cannot pass vacuously. No divergence found, so no kernel changes. `selective_scan_backward_nan` does the same for the Mamba-1 `SelectiveScanBackwardPlan` (no z gate, D skip, bias or softplus; batch 2, 4 channels, d_state 4, 16 steps; probes NaN in dy, u, B, C, delta, A; e.g. a NaN in A gives 125 NaN cells in both): the pattern matches the oracle cell for cell in f32, f16 and bf16, and the control matches on values. No divergence. Not probed: `+inf` inputs, other shapes (chunk sizes, d_state beyond 4), the optional z gate, D skip, delta bias and softplus paths.

**FlashAttention-2 audit.** `crates/baracuda-kernels/tests/fa2_nan_audit.rs` forces the FA2 backend (f16 and bf16) and checks the E0k table on a real device (RTX 4070, sm89): a NaN query row gives that row NaN only; a NaN attended key or value poisons every row that attends it (per kv head under GQA); a `+inf` score gives a NaN row, except under a softcap, where the score is bounded and the row stays finite; a fully masked row (causal with Q > K, or outside a sliding window) is exactly zero. Measured: MHA D=64, GQA (4 q heads, 2 kv heads), D=128 and D=256, sliding window (non-causal and causal), softcap 30, and their combination: 20 of 20 pass, no divergence from the bespoke kernels. A NaN value at a position a row does not attend DOES reach that row on FA2 (UNSPECIFIED by contract, printed not asserted). UNMEASURED: ALiBi, head dims 32/96/192, shapes with Q*K >= 1M, and the FA2 backward.

**Naive attention backward.** `attention_sdpa_backward_nan` runs the naive `baracuda_kernels_sdpa_{f32,f16,bf16}_run` then `..._backward_run` (`SdpaBackwardPlan`, which consumes the SAVED attention matrix) against the same f64 IEEE oracle as the flash backward test (finite control, then NaN in Q, K, V, dO and a `+inf` Q component): the NaN pattern of dQ, dK and dV matches cell for cell in f32, f16 and bf16 (6 of 6 pass), so the naive kernel does NOT have the lse conflation fixed in alpha.210 for the flash kernel. A fully masked row is not probed there (no `lse`; the saved attention row is zeros).

**FA2 backward (`fa2_backward_nan`, f16, d=64, device-tests + fa2_backward).** A NaN or `+inf` query row gives all-NaN `dV` and a NaN `dQ` row, a finite control gives finite gradients (3 of 3 as torch). A NaN KEY differs: `dQ` and `dK` are all NaN but `dV` is NaN only in the poisoned key's row (64 of 8192 elements), where torch gives NaN for every `dV` (row softmax over a NaN score is all NaN). KNOWN DIVERGENCE from the torch convention, measured with f16, d=64, h=1, 128x128, non-causal on the device (RTX 4070, sm_89) against the vendored FA2 v2.8.3 (commit 060c9188). Cause read from vendor `softmax.h`, NOT mutant-isolated (a hypothesis until a mutant on that vendored line shows it): the FA2 forward stores `lse = +inf` for a row whose softmax sum is NaN (`softmax.h`: `sum == 0 || sum != sum`), so the backward's `exp(s * scale - lse)` is 0 for every finite score and NaN only for the NaN score. The NaN still reaches the caller through `dQ` and `dK`. `nan_key_fa2_backward_dv_is_nan_only_for_the_poisoned_key` pins today's behaviour (it was red against the torch expectation, `dV` all NaN, at 64 of 8192). Fuel binds no flash backward; not fixed here (vendored upstream code).

## 0.1.0-alpha.219 - 2026-11-26

The half index family (the Fuel GAP-413 set after MaskedFill, alpha.215), one PR and one fragment. Out-of-range indices are still skipped (a documented divergence from torch; `IndexBoundsPlan` detects them); half scatter-add and the backward kernels use the compare-and-swap add, so the order of additions into one cell is undefined, as torch CUDA atomics.

**GatherPlan, f16 and bf16 sources.** `GatherPlan` (`out[..., j, ...] = src[..., index[..., j, ...], ...]`) now accepts f16 and bf16 sources, i32 and i64 indices. It routes them onto the existing 2-byte bit-copy kernels (`gather_u16`, `gather_i64idx_u16`); a gather has no arithmetic, so every value comes back bit-for-bit (NaN payloads, signalling NaN, -0, infinities, subnormals, the largest finite values). The index policy is the one f32 has: an out-of-range or negative index leaves that output cell untouched (a kernel cannot raise an error; `IndexBoundsPlan` detects it), pinned by a sentinel in the test. Before, `select` returned `Unsupported` for a half source (ROADMAP E3 #3; Fuel's GAP-413 asks for the half index ops). Device test `gather_half` (f16 and bf16; sm89): gather dim first and last on rank 2, the middle dim on rank 3, duplicate indices, a size-1 source, i32 and i64 indices, out-of-range and negative indices: 8 of 8 pass, red on the old plan (`select` returned `Unsupported`, all 8). `ScatterPlan` already took f16/bf16 (its own kernels); `GatherBackwardPlan` and `ScatterAddPlan` half are separate rows (new atomic family for the latter). The CI device run is queued, not claimed.

**ScatterAddPlan, f16 and bf16.** `ScatterAddPlan` (`out[..., index[..., j, ...], ...] += updates[..., j, ...]`) now accepts f16 and bf16, i32 and i64 indices (ROADMAP E3 #4; Fuel's GAP-413). Four new symbols, `baracuda_kernels_scatter_add_{f16,bf16,i64idx_f16,i64idx_bf16}_run`, instantiate the existing scatter-add kernel on `__half` / `__nv_bfloat16`; the add is the library's compare-and-swap loop on the 32-bit word that holds the 2-byte cell (`baracuda::atomic::add`), not a native half atomic. With duplicate target indices the ORDER of the additions into one cell is undefined, so a half result is only as reproducible as the rounding of its partial sums (the plan docs say so); an out-of-range or negative index is skipped, the policy of every indexing plan (`IndexBoundsPlan` detects it). Device test `scatter_add_half` (f16 and bf16; sm89): 200 updates into 3 rows with exactly representable partial sums, 20 runs each for i32 and i64 indices, equal to an f64 accumulation rounded once to the dtype; `+inf + -inf` and a NaN update give NaN, `+inf` plus a finite value gives `+inf`, an untouched cell keeps its exact bits (including a NaN payload); out-of-range and negative indices are skipped: 6 of 6 pass, red on the old plan (`select` returned `Unsupported`). Not measured: sums whose partial sums are inexact (the order dependence is by design, not asserted), and throughput. The CI device run is queued, not claimed.

**GatherBackwardPlan and IndexSelectBackwardPlan, f16 and bf16.** `GatherBackwardPlan` and `IndexSelectBackwardPlan` (the adjoints of `GatherPlan` and `IndexSelectPlan`: scatter-adds of the upstream gradient into `dsrc`) now accept f16 and bf16, i32 and i64 indices (ROADMAP E3; Fuel's GAP-413). Eight new symbols, `baracuda_kernels_{gather,index_select}_backward_{f16,bf16,i64idx_f16,i64idx_bf16}_run`, instantiate the existing backward kernels on `__half` / `__nv_bfloat16`; the add is the library's compare-and-swap loop on the 32-bit word holding the 2-byte cell. As with half `ScatterAddPlan`, the ORDER of additions into one cell is undefined when indices repeat (torch's CUDA `index_add_` / `scatter_add_` atomics are order-nondeterministic too), so a half result is only as reproducible as the rounding of its partial sums; an out-of-range or negative index is skipped, the shared policy of every indexing plan (`IndexBoundsPlan` detects it). Device test `indexing_backward_half` (f16 and bf16; sm89): 200 gradient rows into 3 `dsrc` rows with exactly representable partial sums (20 runs, i32 and i64 indices) for both plans, equal to an f64 accumulation rounded once to the dtype; a NaN gradient poisons its cell only and an untouched NaN cell keeps its exact bits; out-of-range and negative indices skipped: 8 of 8 pass, red on the old plans (`select` returned `Unsupported`). Not measured: sums whose partial sums are inexact (order-dependent by design, not asserted) and throughput. The CI device run is queued, not claimed.

## 0.1.0-alpha.218 - 2026-11-26

New `IndexBoundsPlan`: a device-side bounds check that lets a caller raise on an out-of-range index, as torch does (ROADMAP E4, first slice). The indexing plans (`IndexSelectPlan`, `GatherPlan`, `ScatterPlan`, `ScatterAddPlan`, `IndexAddPlan` and their backwards) are unchanged: they still SKIP an out-of-range or negative index and leave the output cell untouched. `IndexBoundsPlan::run` counts the values of a contiguous i32 or i64 index buffer outside `[0, bound)` into a device `u32` word, reading only the index buffer (it adds no kernel parameter and changes no existing ABI, so one check serves every indexing op and dtype); `clear = false` accumulates one word across several buffers. `IndexBoundsPlan::check` synchronises the stream, reads the word and returns the new `Error::IndexOutOfRange { count }` (the error enum is `#[non_exhaustive]`). `run` adds no host sync, so a captured graph replays it; `check` is the sync point. Not done in this slice: fusing the check into the indexing launches (a second pass over the index buffer is the cost of not touching the kernels), masked ops, and strided index views (make the index contiguous first). Device test `index_bounds`: exact counts for i32 and i64 (negative, `== bound`, `i32::MAX`/`MIN`, an i64 that wraps to a valid i32), zero for in-range and empty, accumulate versus clear, a 2M-element buffer, and the pairing with `IndexSelectPlan` (the cell is skipped, the check reports it). Red on `origin/main`: the plan does not exist (the test does not compile).

## 0.1.0-alpha.217 - 2026-11-26

`baracuda-cuda-emit`, `baracuda-cuda-parse` and `baracuda-cuda-seam` move to 0.60.0 (they follow unpopped's MAJOR.MINOR); `baracuda-seam` takes fireline-announce ~0.11. The workspace takes `unpopped`, `unpopped-vocab` and `unpopped-convert` at ~0.60.1 (the lockfiles resolve 0.60.8), `unpopped-cpu-c` ~0.60.1, `fireline-grammar` / `fireline-synth` / `fireline-announce` ~0.11 and `fishstringer-slang-emit` / `-parse` ~0.10.0. Each lockfile (workspace and `tools/kiss-ref-diff`) holds ONE `unpopped-vocab` (the gate: `cargo tree -i unpopped-vocab` prints one line); two copies broke the seam with type-identity errors in the 0.59 move.

`unpopped-vocab` 0.60 adds seven `ElementKind` rows (`F128`, `I128`, `U128`, `I256`, `U256`, `F8E3M4`, `F8UE4M3`; KISS 0.24.0) and `KernelError::DtypeNotComputed`. Every exhaustive match over `ElementKind` in this workspace now names them: the CUTLASS arms (`baracuda-cutlass`) and the byte-width / dispatch tables of `ContiguizePlan`, `WriteSlicePlan` and the sub-byte cast decline them (no kernel moves these types yet). In `baracuda-cuda-emit` the CHECKER (unpopped) refuses a kernel that declares one as a buffer with `DtypeNotComputed`, and the emitter's own dtype gate (`Cuda.supports_dtype`, `scalar_ctype`) declines each too; test `the_seven_new_element_rows_are_each_declined_by_name` asserts both, with `F32` as the positive control and a mutant that fails it. Measured on NVRTC 13.3 (sm_89): `__int128` compiles only with `--device-int128`; `__float128` and `_Float128` do not; `__nv_fp8_e4m3` / `__nv_fp8_e5m2` do; `__nv_fp8_e3m4` does not exist. The rows to lower later are recorded in ROADMAP S14.

## 0.1.0-alpha.216 - 2026-11-26

`baracuda-cuda-emit` now lowers an exclusive integer `Max` / `Min` warp scan (`Collective { kind: Scan { exclusive: true } }`, subgroup scope): lane 0 gets the fold's identity as unpopped 0.58.4's oracle defines it, the type's least value for `Max` and its greatest for `Min` (i32, i64, u32 in the CUDA type table). Before, any exclusive scan other than `Sum`/`And`/`Or`/`Xor` was refused ("an exclusive `Max` scan has no identity"). Still refused BY NAME, never by default: a float `Max`/`Min` (its NaN rule is not pinned down) and every `Prod` (there is no `Prod` fold), both by the fold before the identity is reached. Tests `exclusive_scans`: source-shape pins (red on the old emitter: 2 of 3 failed) and, behind `nvrtc` + `device-tests`, an sm_89 NVRTC compile plus a DEVICE run of the lowered exclusive Max/Min scans for i32, i64 and u32 on a 64-thread block (two warps; a prefix holding the extreme, all lanes the extreme, all lanes the opposite extreme, ascending, descending), equal to unpopped's oracle (`run_launch_with_subgroup`) and to a hand fold: red on the old emitter (refused: "an exclusive `Max` scan has no identity"), green on the new. The float and `Prod` refusals are tracked by ROADMAP S13.

The decline tests also take the published `unpopped::fixtures` (added in unpopped 0.58.5; a dev-dependency feature `fixtures` on the workspace's unpopped ~0.59.1, no lockfile change): `fixtures_decline` runs the one checker-valid fixture of every `Stmt` variant through the emitter and pins the census: 15 variants lower, 27 are refused with a typed emitter refusal (never the checker's `ill-formed` text), 4 fixtures are modules the backend has no entry point for. A mutant that makes `GridDepWait` silently skip fails the census. Where the emitter stops a refused fixture is pinned too: 7 at the statement's own arm (MaskedLoad, MaskedStore, AtomicRmw, AtomicCas, GridDepWait, GridDepLaunchDependents, Fence) and 20 earlier (14 at the launch shape, 6 at an allocation), at the launch shape or an allocation (Wgmma*, Tcgen05*, Mma, Matrix*, Collective, Mbar*, Copy*), where the published fixture's own launch or allocation stops the emitter before the statement's arm; for those the hand-built kernels of `unlowered_statements` stay (their statement-arm text is the one proven there). `fixtures_decline` launches nothing (lowering only); the scans run on the device as above.

## 0.1.0-alpha.215 - 2026-11-26

`masked_fill` had kernels for f32, f64, i32 and bool only. It now has a 2-byte kernel (`masked_fill_u16`, and `masked_fill_backward_u16`) used for f16 and bf16: the select between the source and the fill runs on the raw 16-bit values, and the fill value travels as its bit pattern in the low 16 bits of `fill_bits` (`MaskedFillDescriptor::new_f16` / `new_bf16`), so `-inf`, the most negative finite value (`-65504` for f16), a NaN payload and `-0` all fill exactly and stay distinct; nothing converts through f32. The backward writes `+0` at masked positions and copies `dout` elsewhere. Device test `masked_fill_half` (the five fills above; a source with NaN payloads, infinities, subnormals and `-0`; masks of 0, 1 and other non-zero bytes; size 1, an odd length, rank 2 and 3; the backward with a sentinel proving masked cells are written): red on the old plans (`Unsupported`, 6 of 6), green on the new ones; the f32/f64/i32/bool smoke tests still pass. This is the half `MaskedFill` that Fuel's decomposed attention (`MaskedFill(-inf)` on [B, Hq, Sq, Sk] scores) needs on CUDA; Fuel binds it after it ships (GAP-413).

## 0.1.0-alpha.214 - 2026-11-26

`baracuda-cuda-emit`, `baracuda-cuda-parse` and `baracuda-cuda-seam` move to 0.59.0 to match unpopped 0.59 (the emitter/parser exception to the one-version rule). The workspace pins `unpopped`, `unpopped-vocab`, `unpopped-convert` and (dev) `unpopped-cpu-c` to ~0.59.1; the seam crates take `fireline-grammar` / `-synth` / `-announce` ~0.10 (0.10.0 is on unpopped-vocab ~0.59: its `JitRequest` carries unpopped types) and the CUDA test dev-dependencies take `fishstringer-slang-emit` / `-parse` ~0.8 (0.8.0 is on unpopped 0.59); `seam_pin` pins fireline ~0.10. `tools/kiss-ref-diff` (a non-member with its own lockfile) moves to unpopped / unpopped-vocab ~0.59.1 too. The dependency graph holds ONE copy of `unpopped-vocab` (0.59.1) in both lockfiles; before, fireline 0.9 and fishstringer 0.7 kept a second 0.58 copy and `baracuda-cuda-seam` failed to compile with type-identity errors.

What unpopped 0.59 changes at run time (U63, behaviour only, nothing breaks at compile time): `check_kernel` / `check_module` refuse a subgroup `Collective` / `CollectiveTuple` after a `Return` under lane-dependent control (`KernelError::CollectiveAfterReturn`, a new unit variant of a `non_exhaustive` enum) and admit control built from `threadIdx.y` / `.z` when the launch states one subgroup size dividing `block.x`. No baracuda test flipped (486 tests passed, 0 failed across `baracuda-cuda-emit`, `-parse`, `-seam`, `-cuda-seam`; the previously red `backend_declines`, `fuzz`, the `convert` tests and the cuda-seam lib build are green). No `KernelError` wildcard arm exists in `crates/*/src` (grep, control: the same grep finds `KernelError` in cuda-emit tests). The emitter lowers none of the divergent-return shapes, so there is nothing to admit or refuse in baracuda's own kernels: the mmvq row guard (`row = blockIdx.x*blockDim.y + threadIdx.y; if (row >= nrows) return;` before a shuffle, block `(32, Y, 1)`) is CUDA source, not IR.

## 0.1.0-alpha.213 - 2026-11-26

CI only; no crate changes. `.github/workflows/device-tests-kernel-features.yml` (weekly schedule plus `workflow_dispatch`, runs on the self-hosted GPU runner) gains `concurrency: {group: device-tests-kernel-features, cancel-in-progress: false}`, the same pattern as `device-tests.yml`: a started run always finishes, and of the runs still waiting only the newest is kept. It has its own group rather than sharing `device-tests`, because one shared group would let a waiting run of one workflow replace a waiting run of the other, and they cover different tests. Triggers, the `DEVICE_RUNNER_ENABLED` gate and every step are unchanged.

## 0.1.0-alpha.212 - 2026-11-26

CI only; no crate changes. `.github/workflows/device-tests.yml` gains `concurrency: {group: device-tests, cancel-in-progress: false}`. The device job runs on one machine for hours, and every push to main used to queue another run (19 deep on 2026-11-26). Now a run that has started always finishes (`cancel-in-progress: false`), and of the runs still waiting only the newest is kept; GitHub reports a replaced run as cancelled, not failed. The workflow's triggers (push to main, the nightly schedule, `workflow_dispatch`), its `if: vars.DEVICE_RUNNER_ENABLED == 'true'` gate and its steps are unchanged.

## 0.1.0-alpha.211 - 2026-11-26

`UniqueConsecutivePlan` (`baracuda_kernels_unique_consecutive_{f32,f64,i32}_run`) numbered each run's output slot with a per-row `atomicAdd`, so the runs came back in block-race order, not row order, and wrote `counts = 1` for every run (the plan's own rustdoc said "NOT input-order" and the `return_counts` flag was "reserved"). `torch.unique_consecutive` returns the runs in order and the run LENGTHS, so any caller that used the output as that op got silently wrong order and counts. The kernel is now an ordered scan-based compaction (one block per row, a block scan per 1024-wide chunk with a carry across chunks, no atomics for slot numbering): slot k is the k-th run, `counts[k]` its length, `values[k]` its first element, and `counter[row]` the true run count (it can exceed `max_unique`; the extra runs are dropped, cells past the counter are untouched). Equality is `==`: every NaN is its own run (NaN != NaN, as torch) and `-0.0` and `+0.0` are one run. Rows of any length work (the old grid-stride loop did too; the new one keeps order across chunks). New: `i64` (`baracuda_kernels_unique_consecutive_i64_run`).

**Affected published versions** (read from the published `baracuda-kernels-sys` .crate files, not tags): 0.0.1-alpha.26 (the first published version; it already holds the atomicAdd slot assignment and `counts = 1`) through 0.1.0-alpha.210; `UniqueConsecutivePlan` is a real kernel launch in the `baracuda-kernels` .crate of alpha.26 and alpha.210 (not a stub). Reach: Fuel origin/main 0 hits for `unique_consecutive` / `UniqueConsecutive` in any file (positive control: the same checkout holds 1 `baracuda_kernels_flash_sdpa_` binding), lightbulb 0, rockfish, bonefish, vulkane, fishstringer 0. Not shown to be a vulnerability: no GitHub advisory and no RustSec advisory found.

Device test `unique_consecutive_order` (f32, f64, i32, i64; sm89; each case run 10 to 50 times to expose a slot race): run order and run lengths against a host oracle, an unsorted row, independent rows, NaN never equal and signed zeros one run, rows of 3000 and 5000 elements (runs straddling the 1024 and 2048 chunk boundaries, 2500 short runs, one run spanning three chunks), a count past `max_unique`, zero-width rows. Red on the old kernel: `f32 rep 0 row 0 slot 0: run length` was 1, expected 2. The existing `unique_consecutive_smoke` still passes. The CI device run is queued, not claimed. `UniquePlan` (sort then this dedup, ROADMAP E0b) is still a declining stub; it is wired in a follow-up that composes this kernel.

## 0.1.0-alpha.210 - 2026-11-26

The bespoke flash attention backward (`baracuda_kernels_flash_sdpa_{f32,f16,bf16,f64}_backward_run`, `FlashSdpaBackwardPlan`) rebuilt each probability as `p = exp(s - lse)` but set `p = 0` whenever `lse` was not finite. That guard is right for `lse = -inf` (a fully masked row: zero gradient, unchanged) and wrong for a NaN `lse`, which the forward produces for a row holding a NaN query or a NaN or `+inf` score: torch's `dV = P^T dO` is then NaN everywhere, and the kernel returned a FINITE `dV` (the NaN row's contribution silently dropped). `dQ` and `dK` were already NaN through the `D = rowsum(dO * y)` term, so only `dV` hid the NaN; a diverging model got finite value gradients. The guard is now `lse == -inf` only. NaN in V or in dO, a finite input, and the fully masked row (zero gradient) are unchanged.

**Affected published versions** (read from the published `baracuda-kernels-sys` .crate files, not tags): 0.0.1-alpha.26 (the first published version that contains the flash backward; alpha.20 to alpha.24 are not on crates.io) through 0.1.0-alpha.209; the guard is present in the .crate of alpha.26, 27, 60, 202 and 209. Reach: Fuel's origin/main binds no flash_sdpa backward symbol (grep 0 hits for `flash_sdpa_backward` / `FlashSdpaBackward`; the same grep finds the forward binding, 1 hit); lightbulb 0 hits. Not shown to be a vulnerability: no GitHub advisory and no RustSec advisory found.

Device test `attention_backward_nan` (f32, f16, bf16; sm89): the finite control matches a CPU f64 oracle; NaN in Q, NaN in K and a `+inf` Q component each give an all-NaN `dV` (red on the old kernel: 2048 of 2048 `dV` elements finite, in all three dtypes); NaN in V and in dO already matched. UNPROBED: the vendored FA2 backward, the naive `SdpaBackwardPlan` (it takes the saved attention matrix, so a NaN passes through), a NaN V at a causally masked-out position (UNSPECIFIED, as in the forward).

## 0.1.0-alpha.209 - 2026-11-26

The emitter, parser and seam crates move to 0.58.0 to match unpopped 0.58.0 (the emitter/parser exception to the one-version rule). unpopped 0.58.0 adds `Stmt::Tcgen05Alloc` / `Tcgen05Dealloc` / `Tcgen05RelinquishPermit`, `KernelTrap::TmemMisuse`, the `Tcgen05Mma` fields `m` and `d_lane`, `Wgmma` `a_regs`, and (additive) `CopyUnpack`, an FP8 `b_ty` and 8-bit canonical layouts. `baracuda-cuda-emit` lowers none of the `tcgen05` family: `Tcgen05RelinquishPermit` reaches the emitter's "not lowered by the CUDA backend yet" arm and `Tcgen05Alloc` / `Tcgen05Dealloc` are refused at the tensor-memory allocation they name (the allocation is only used by `Tcgen05Mma` / `Tcgen05Ld`, also refused); each refusal is explicit, never a default. The new decline tests use checker-valid fixtures, so the text they assert is the emitter's (mutant-checked), not the IR checker's. The seam crates take fireline ~0.9 (0.9.0 is on unpopped-vocab ~0.58) and the CUDA test dev-dependencies fishstringer-slang-emit / -parse ~0.7 (0.7.0 is on unpopped 0.58); `seam_pin` pins fireline ~0.9.

## 0.1.0-alpha.208 - 2026-11-26

`IndexSelectPlan` now takes f16 and bf16 sources. It routes them onto the existing 2-byte bit-copy kernels (`index_select_u16`, `index_select_i64idx_u16`); a gather has no arithmetic, so every value comes back bit-for-bit (NaN payloads, signalling NaN, -0, infinities, subnormals, the largest finite values). The index policy is the one f32 has: an out-of-range or negative index leaves that output cell untouched (a kernel cannot raise an error), pinned by a sentinel in the test. Device test `index_select_half` (select dim first, middle and last; i32 and i64 indices; duplicate indices; a size-1 source; out-of-range indices): red on the old plan (`Unsupported`, 10 of 10), green on the new one; the f32/f64/i32 smoke tests still pass. Unlike `gather_rows_{f16,bf16}`, `index_select` is not graph-capture safe (its by-value 160-byte parameter block, see the note in `build.rs`); use `gather_rows` for a captured decode-shaped lookup. Documented divergence from torch, now stated on every indexing plan (f32 and half alike): torch raises on an out-of-range index, these kernels skip it and leave the output cell untouched (it may hold stale data); ROADMAP E4 tracks a device error flag that turns it into a typed error.

## 0.1.0-alpha.207 - 2026-11-26

The Std reduction backward computed `dy * (x - mean) / (m * y)`; for a constant group the standard deviation `y` is 0 and the result was 0/0 = NaN. torch's `std_backward` masks `result == 0` to a zero gradient, and so does the kernel now. A NaN standard deviation (a NaN in the group, or no divisor) still gives NaN. One kernel template serves f32, f16, bf16 and f64; the device test runs f32 and f64. Device test `reduce_std_backward_zero`: red on the old kernel, green on the fix; the existing Std backward smoke tests still pass.

## 0.1.0-alpha.206 - 2026-11-26

`log_cumsum_exp_backward` computes `dx[k] = sum_i dy[i] * exp(x[k] - y[i])`. When a prefix of the input is all `-inf` (leading masked entries), `x[k]` and `y[i]` are both `-inf` and the weight was `exp(-inf - -inf) = NaN`, so `dx` was NaN although the forward result is a clean `-inf`. Torch's weight there is 0 (zero mass); the kernel now skips exactly the `-inf`/`-inf` pair. `+inf` / `+inf` stays NaN and a NaN in `x`, `y` or `dy` still poisons the sum. f32, f16, bf16, f64, forward and reverse. Device test `scan_log_cumsum_exp_backward_neginf`: red on the old kernel (8 of 8), green on the fix; the existing smoke test still passes. KISS `spec/ops.md` has no logcumsumexp clause (a grep for it finds nothing; the same grep for `cumsum` finds `spec/ops.md`), so the torch convention applies (pm-kernels ruling).

## 0.1.0-alpha.205 - 2026-11-25

The Prod reduction backward computed `dy * y / x` everywhere, so the zero slot of a group with a zero gave 0/0 = NaN. It is now torch-exact: a group with no zero keeps `dy * y / x`; a group with a zero gets, per slot, `dy * (product of the elements before) * (product of the elements after)`, i.e. the product of the rest at the one zero slot and 0 elsewhere (0 everywhere with two zeros); a NaN reaches the slots whose product holds it. No new symbol and no ABI change: the launcher finds the reduced axis from the broadcast dy / y strides, as the Max/Min backward does, and runs one block per group; a reduction with no axis (every group one element) gives `dy`. f32, f16, bf16, f64. Device test `reduce_prod_backward_zeros` (zeros at 0, 1, 2 positions plus NaN, groups of 4 and 1000, first/middle/last axis, size-1 axes, a length-1 reduced axis; a strided saved `x` is refused by the plan): red on the old kernel, green on the fix.

## 0.1.0-alpha.204 - 2026-11-25

The norm2 (L2) reduction backward computed `dy * x / y`; when every element of a reduced group is zero, `y == 0` and the result was 0/0 = NaN. torch masks that case to 0 (the subgradient at the origin). It now returns 0 there; a NaN norm still gives NaN. f32, f16, bf16, f64. Device test `reduce_norm2_backward_zero`: red on the old kernel, green on the fix.

## 0.1.0-alpha.203 - 2026-11-25

The cumprod backward kernel computed `dy * y / x[j]`, so every zero in the input produced inf or NaN (torch gives the exact gradient). It now multiplies the other elements instead of dividing: `dx[j] = (prod of x before j) * sum_{i >= j} dy[i] * (prod of x between j and i)`, mirrored for a reverse scan. A zero at `x[j]` gets its true gradient, and a NaN `x[j]` still gives NaN (torch divides by it). f32, f16, bf16 and f64. Device test `scan_cumprod_backward_zeros` (zeros at 0, 1 and 2 positions and a NaN row, forward and reverse): red on the old kernel (NaN at the zero slot), green on the fix.
Retraction: the `proxy_fence` and `named_barrier` refusal tests added with the unpopped 0.57.0 rebuild (alpha.202) passed on the IR checker's refusal text, not the emitter's, so they proved only what `check_kernel` refuses; `unlowered_statements` (checker-valid fixtures, mutant-checked) is the test that reaches the emitter's refusal arm.

## 0.1.0-alpha.202 - 2026-11-25

The emitter, parser and seam crates move to 0.57.0 to match unpopped 0.57.0. `baracuda-cuda-emit` now lowers `Stmt::ProxyFence { space: Shared }` to `fence.proxy.async.shared::cta` (ptxas accepts it for sm_90 and refuses it for sm_89, as the ISA says); any other space is refused with a reason. The other new 0.57.0 statements and the `Wgmma`/`Tcgen05` operand-layout fields stay refused with an explicit reason ("not lowered by the CUDA backend yet"), never a default. The CUDA test dev-dependencies move to fishstringer-slang-emit/-parse ~0.6.0 (on unpopped 0.57.0), which now emits `Copysign` and `Nextafter` instead of declining them; `backend_declines` asserts the new lowering. The seam crates take fireline ~0.8.

## 0.1.0-alpha.201 - 2026-11-25

`SearchsortedPlan<f32|f64>` compared with a plain `<`, so a NaN query always returned 0 and a sequence ending in NaN was mis-searched. It now uses the NaN-largest order shared with sort/topk: a NaN query gives the first NaN index (left) or `len` (right), and +inf sorts before NaN. One deviation from torch is stated in OP-MATRIX: a NaN query against a NaN-containing sequence gives the first-NaN index for left (torch: `len`). The plan has no f16/bf16. Affects baracuda-kernels-sys from 0.0.1-alpha.26 (read from the published .crate). Fuel does not bind searchsorted (0 hits in `git grep` on origin/main; the same query finds 35 files for `topk`).

## 0.1.0-alpha.200 - 2026-11-25

`baracuda-cuda-parse/tests/shared_align.rs` read `../../baracuda-kernels-sys/vendor/flashinfer/.../sampling.cuh`, outside its crate (SUP-004: the packaged `.crate` would carry a test that cannot run). It now lives in `baracuda-kernels-sys/tests/` next to the vendored file, with a path-only dev-dependency on `baracuda-cuda-parse` (dropped from the published manifest), and CI runs it in the driver-free job (sm80 leg). The portfolio workflow pin moves to CodeRipper 0.48.1 (coderipper#375, 467fd259), which grades a documented `pub const` of a public type Info (the `ERROR_UNKNOWN` MOD-011 Medium). ROADMAP.md gains the ranked Unpopped union rows S1-S11 (sm_90/sm_100 emitter requirements) and H1 (`baracuda-hip-emit`).

## 0.1.0-alpha.199 - 2026-11-25

The two sm89 flash kernels (`baracuda_kernels_flash_sdpa_sm89_{f16,bf16}_run` and the `_strided_run` siblings that `FlashSdpaPlan` uses on sm_89) had the same row softmax as the generic flash kernel fixed in the previous release: a row maximum taken with `if (v > m)`, which a NaN never wins, and a non-finite maximum read as "fully masked, write zeros". A query row holding a NaN came out as an all-zero output row with `lse = -inf` and the NaN disappeared; a `+inf` score did the same. A NaN or `+inf` score now poisons its row (output and `lse` NaN) and only that row; a fully masked row is unchanged (these kernels have only the causal mask, which never masks a whole row), and a NaN value at a masked-out position is unspecified. `flash_decoding` (f16, bf16) was probed and needed no change: a NaN query, an attended NaN key in any split-K chunk, an attended NaN value and a `+inf` query component all already give a NaN head (a NaN chunk sum survives the split-K merge: `0 * NaN` is NaN), so only a regression test was added. The decoding API has no mask, so the fully masked row cannot be expressed there. Affected: `baracuda-kernels` and `baracuda-kernels-sys` from 0.0.1-alpha.26 (the sm89 kernels are in that .crate) through 0.1.0-alpha.198. New `tests/flash_sdpa_sm89_nan.rs` (4 device tests: f16 and bf16, regular and strided): 4 of 4 failed before (a NaN query row returned zeros), 4 of 4 pass after; new `tests/flash_decoding_nan.rs` (2 device tests, f16 and bf16, three split-K chunks): 2 of 2 pass on the unchanged kernel.

## 0.1.0-alpha.198 - 2026-11-25

The row softmax of `baracuda_kernels_flash_sdpa_<dtype>_run`, `baracuda_kernels_sdpa_<dtype>_arbmask_run` and the naive `SdpaPlan` (f32, f64, f16, bf16) took its row maximum with `if (v > m) m = v`, which a NaN never wins, and read a non-finite maximum as "fully masked, write zeros". A query row holding a NaN scored all NaN, kept the maximum at `-inf`, and was written as an all-zero output row (and `lse = -inf`): the NaN disappeared, so a diverging model kept producing zeros instead of NaN. A `+inf` score (for example a `+inf` additive mask entry) also produced zeros (torch: NaN). Now a NaN or `+inf` score poisons its row: the output row, and `lse` / `attn`, are NaN, and only that row (torch.softmax inside attention). A fully masked row (every score `-inf`, no NaN) is unchanged: zeros with `lse = -inf` (the inference convention). A NaN key or value that a row attends to (weight above 0) makes that row NaN; a NaN value at a position with weight 0 (masked out, for example causal) is unspecified: these kernels skip a zero weight and currently ignore it, but that is not guaranteed and no test pins it. Rows without a NaN are unchanged. Not changed here: `flash_decoding`, the sm89 flash kernels and the backward kernels (separate PRs), and the vendored FA2 launcher. Affected: `baracuda-kernels` and `baracuda-kernels-sys` from 0.0.1-alpha.26 (`flash_sdpa`, `sdpa`; the first published version) and 0.0.1-alpha.58 (`arbmask`; absent from the alpha.55 .crate) through 0.1.0-alpha.197. New `tests/attention_nan_rows.rs` (10 device tests: flash_sdpa f32, f64, f16, bf16 through the FFI Fuel binds, arbmask f32, f64, f16, bf16 through the FFI, and the naive plan f32, f64): 10 of 10 failed before (a NaN query row came back as zeros), 10 of 10 pass after.

## 0.1.0-alpha.197 - 2026-11-25

`HistogramPlan` (f32, f64) skipped out-of-range values with `if (v < lo || v > hi) continue;`. Every comparison with NaN is false, so a NaN was not skipped: it fell through to `(int32_t)((v - lo) * scale)`, which converts NaN to 0, and was counted in bin 0 (a row `[NaN, 0.1, 0.5, NaN, 1.0]` over `[0, 1]` in 4 bins returned `[3, 0, 1, 1]`, not `[1, 0, 1, 1]`). The test is now `!(v >= lo && v <= hi)`, so NaN is ignored like the values below `lo` and above `hi` (`+-inf` too), which is torch.histc ("elements lower than min and higher than max and NaN elements are ignored"). Inputs without a NaN are unchanged. Affected: `baracuda-kernels` and `baracuda-kernels-sys` from 0.0.1-alpha.26 (the first published version; the file is in that .crate) through 0.1.0-alpha.196. New `tests/histogram_nan.rs` (2 device tests, f32 and f64; NaN, `+-inf`, out-of-range values and `hi` itself): 2 of 2 failed before (`[4, 0, 1, 1]`, three NaNs counted), 2 of 2 pass after. `bincount` takes integers and is unaffected.

## 0.1.0-alpha.196 - 2026-11-25

`ReducePlan` `Var` / `Std` (and `ReduceBackwardPlan` `Var` / `Std`) used the divisor `n - correction` when it was positive and otherwise returned 0 in the forward pass and divided by 1 in the backward pass, so the variance of one element at the default `correction = 1` came out 0. They now follow torch.var / std: the divisor is `max(0, n - correction)` and the division is IEEE, so `extent == correction` gives NaN (0/0), `extent < correction` gives inf (NaN when the sum of squares is 0), and a divisor of at least 1 is unchanged. `var [5]` at correction 1 is NaN (was 0), `var [1, 3]` at correction 2 is inf (was 0), `var [5]` at correction 2 is NaN (was 0), `var [1, 3]` at correction 1 is 2 and `var [5]` at correction 0 is 0 (both as before). `Std` is the square root of that. The Var backward `dx = dy * 2 * (x - mean) / divisor` uses the same divisor (NaN for `[5]` at correction 1, `-inf` / `inf` for `[1, 3]` at correction 2). Affected: `baracuda-kernels` and `baracuda-kernels-sys` from 0.0.1-alpha.26 (the first published version; the file is in that .crate) through 0.1.0-alpha.195; direct users only (Fuel computes variance as a recipe and does not bind these kernels). New `tests/reduce_var_std_divisor.rs` (8 device tests: f32, f64, f16, bf16, forward Var and Std and the Var backward): 8 of 8 failed before, 8 of 8 pass after.

## 0.1.0-alpha.195 - 2026-11-25

`ReduceBackwardPlan` for `ReduceKind::Max` / `Min` gave EVERY position with `x == y` the full upstream `dy`, so a row with `k` tied maxima received `k` times the gradient it should (`[3, 3, 1]` with `dy = 4` returned `[4, 4, 0]`). It now splits `dy` evenly across the tied positions of each reduced group: `dx = dy / count`, where `count` is the number of positions with `x == y`, clamped to at least 1 (`[3, 3, 1]` returns `[2, 2, 0]`; an all-equal row of 3 returns `dy / 3` each). A row holding a NaN has no position with `x == y` (`NaN == NaN` is false), so its gradient is all zeros, as in Fuel's CPU kernel (torch computes `0/0` there and returns NaN). This is torch.amax / amin (`scale_grad_by_count`), JAX (`_reduce_chooser_jvp_rule` divides by the location counts) and Fuel's CPU `reduce_max_to_backward`. The old kernel's header called the full-gradient rule "the JAX convention"; that was wrong, JAX splits too. Rows without ties are unchanged. Affected: `baracuda-kernels` and `baracuda-kernels-sys` from 0.0.1-alpha.26 (the first published version; the file is in that .crate) through 0.1.0-alpha.194; direct users of `ReduceBackwardPlan` only (Fuel does not bind it). Implementation: one block per reduced group counts the ties, then writes `dy / count` to them and 0 to the rest (O(numel), no ABI change). New `tests/reduce_max_min_backward_ties.rs` (5 device tests: f32, f64, f16, bf16 on 3-D strided groups with NaN groups, plus the examples): 5 of 5 failed before, 5 of 5 pass after.

## 0.1.0-alpha.194 - 2026-11-25

`ArgReducePlan` (`ArgReduceKind::Argmax` / `Argmin`; f32, f64, f16, bf16; i64, u32 and i32 index outputs) replaced its best value only when the new value was strictly greater (`>`) or smaller (`<`) than it. A NaN is neither, so it counted only when it sat at index 0: `argmax [1, NaN, 0, 5]` returned 3 and `argmin` returned 2, while `[NaN, 1, 5]` returned 0 and `[1, 5, NaN]` returned 1. The result now follows torch.argmax / argmin and Fuel's CPU kernels: the FIRST NaN wins and stays, otherwise the first index of the extremum (ties keep the earlier index; `-0.0` and `+0.0` are equal). `[1, NaN, 0, 5]` gives 1 for both, `[1, 5, NaN]` gives 2, `[3, NaN, NaN, 1]` gives 1, `[NaN, NaN, NaN]` gives 0, `[5, 5, 2, 2]` gives 0 and 2. Rows without a NaN are unchanged. f64 is compared in f64 (a pair equal at f32 precision is not a tie; measured, unchanged). Affected: `baracuda-kernels` and `baracuda-kernels-sys` from 0.0.1-alpha.26 (the first published version; the file is in that .crate) through 0.1.0-alpha.192. New `tests/arg_reduce_nan.rs` (9 device tests: Fuel's 8 spec vectors per dtype, a 400-row by 37 property test per dtype against a closed form, and the f64 precision vector): 8 of 9 failed before (234 wrong rows each), 9 of 9 pass after.

## 0.1.0-alpha.193 - 2026-11-25

`ReducePlan` `LogSumExp` shifted by the row maximum, so a row whose maximum is infinite (all `-inf`, or any `+inf`) computed `inf - inf = NaN`: `logsumexp [-inf, -inf]` returned NaN (torch: `-inf`) and `logsumexp [inf, -inf]` returned NaN (torch: `inf`). A row that is infinite is now shifted by 0, which gives `-inf` and `inf`. `ScanPlan` `LogCumsumExp` had the same flaw in its running-max scan and also lost a NaN seen before any finite value (`[NaN, 1]` returned `[NaN, 1]`, torch `[NaN, NaN]`; `[-inf, 1, -inf]` returned `[NaN, 1, 1]`, torch `[-inf, 1, 1]`; `[inf, inf]` returned `[NaN, NaN]`). The scan now treats a NaN as sticky, a `+inf` as making every later prefix `+inf`, and a `-inf` as adding nothing. Rows of finite values are unchanged. Affected: `baracuda-kernels` and `baracuda-kernels-sys` from 0.0.1-alpha.26 (the first published version; the file is in that .crate) through 0.1.0-alpha.190. The backward kernels are not changed here. New `tests/logsumexp_inf_nan.rs` (8 device tests: f32, f64, f16, bf16, forward reduce and scan in both scan directions, rows with NaN, +-inf and finite values, against an f64 closed form).

## 0.1.0-alpha.192 - 2026-11-25

`ReducePlan` `Max` / `Min` (f32, f64, f16, bf16) folded with `fmax` / `fmin`, which skip NaN: `max [1, NaN, 0, 5]` returned 5. They now propagate NaN (torch.max / min / amax / amin, and the NaN-propagating Maximum / Minimum fold of Fuel's CPU reductions): any NaN in the row gives NaN. Among equal values the first one seen is kept, so the first of `-0.0` / `+0.0` survives. The `reduce_max_to_*` / `reduce_min_to_*` primitives (`ReduceMaxTo` / `ReduceMinTo`) combined with `(a > b) ? a : b`, which dropped or kept a NaN depending on its position, and started from `-FLT_MAX` / `+FLT_MAX`, so an all `-inf` row came out `-FLT_MAX`; they now propagate NaN the same way and start from `-inf` / `+inf`. Rows without a NaN are unchanged except the all-infinite case. A call with an empty reduction axis is still declined by the launcher (status 2), as before. Affected: `baracuda-kernels` and `baracuda-kernels-sys` from 0.0.1-alpha.26 (axis kernels; the first published version, read from the .crate) and 0.0.1-alpha.46 (`reduce_*_to`; absent from the alpha.45 .crate) through 0.1.0-alpha.190. The backward kernels (`reduce_max_min_backward`) are not changed here. New `tests/reduce_max_min_nan.rs` (9 device tests: f32, f64, f16, bf16 axis Max and Min, plus the f32 `_to` primitives, against a closed form): 9 of 9 failed before (22 to 23 wrong rows each), 9 of 9 pass after.

## 0.1.0-alpha.191 - 2026-11-25

`UniquePlan::run` (`baracuda-kernels`) only ran the sort into `sorted_scratch` and returned `Ok(())` without ever writing `values`, `counts` or `counter`, so every call looked successful and produced an empty result. This was so from 0.0.1-alpha.26 (the first published version; the file is in that .crate) through 0.1.0-alpha.189; no known consumer (Fuel has no `UniquePlan` binding). `run` now returns `Error::Unsupported` before doing any work, and the rustdoc and `OP-MATRIX.md` say so. To get `unique`, sort with `SortPlan` and dedup the sorted row with `UniqueConsecutivePlan`. The real composition is ROADMAP E0b. `tests/unique_plan_declines.rs` asserts the error and that the counter is untouched.

## 0.1.0-alpha.190 - 2026-11-25

`ScanPlan` with `ScanKind::Cummax` / `Cummin` started from `-inf` / `+inf` and replaced the running value only when `x > acc` / `x < acc`. A NaN is neither, so it was never taken: a leading NaN came out as the identity (`cummax [NaN, 1, 5]` returned `[-inf, 1, 5]`, `cummin` returned `[inf, 1, 1]`) and a NaN later in the row was skipped (`cummax [1, NaN, 0, 5]` returned `[1, 1, 1, 5]`). The torch convention is that NaN is sticky: the first NaN becomes the running value and stays. The four forward functors (f32, f64, f16, bf16, both ops) and the shared `scan_cummax_min_backward_kernel` (generic body and the four f16/bf16 specialisations) now follow it, and the backward walk puts the gradient on the first NaN from then on, matching the forward value. Rows without a NaN are unchanged. Affected: `baracuda-kernels` and `baracuda-kernels-sys` from 0.0.1-alpha.26 (the first published version; the file is in that .crate) through 0.1.0-alpha.189. New `tests/scan_cummax_nan.rs` (8 device tests: f32 and f64, cummax and cummin, forward and backward, both scan directions, rows with NaN, +-inf, -0.0 and ties, against a CPU reference): 8 of 8 failed before (up to 1381 mismatches), 8 of 8 pass after.

## 0.1.0-alpha.189 - 2026-11-25

`ArgsortPlan` for `row_len > 1024` runs a CUB segmented radix sort, which orders a float by its bit pattern. A NaN with the sign bit set (`0xFFC00000` f32, `0xFFF8000000000000` f64) therefore came out FIRST in an ascending sort and LAST in a descending one, while every other path (and the NaN-largest convention of #429/#430) puts NaN largest. A positive NaN was already correct. The keys are now staged through a small kernel that rewrites every NaN to the positive quiet NaN before the radix pass; only indices are returned, so nothing observable changes except the order. `-0.0` and `+0.0` already tied in index order on this path (measured) and are unchanged. Affected: `baracuda-kernels` and `baracuda-kernels-sys` from 0.0.1-alpha.54 (the first tag containing `baracuda_sort_big.cuh`, added 2026-05-27 by 254ea978b) through 0.1.0-alpha.188. `tests/sort_nan_audit.rs` now generates sign-bit NaNs at every length including `n = 2000` (64 violating rows before, 0 after) and gains `argsort_big_zeros_of_both_signs_are_ties`.

## 0.1.0-alpha.188 - 2026-11-25

The block-bitonic sort comparator (`cmp_swap_needed` in `baracuda_sort.cuh`) called a NaN "equal to everything" (neither `<` nor `>`), which is not a strict weak order, so a row with a NaN came out unsorted (`[1, NaN, 9, 2]` ascending returned a NaN before the 2). **Separately, and with no NaN involved:** `MsortPlan`'s stable tie-break flipped with the bitonic block direction, so a row of finite values with equal keys could come out with equal keys in descending index order: `msort` was **not stable** although it is documented as stable (a stable sort used for multi-key sorting is silently corrupted by this). Both are fixed with one strict total order over (value, index), **NaN is the largest value** (last ascending, first descending), **equal values in ascending index order**, which also makes `sort` and `argsort` deterministic on ties. The order lives in ONE definition, `baracuda::sort::total_order_precedes`, which `baracuda_topk.cuh` now includes too (the top-k fix of alpha.187, which ships with alpha.188 and is never published alone, had a second copy; there is one now). **Affected published versions: `baracuda-kernels` and `baracuda-kernels-sys` 0.0.1-alpha.26 (2026-05-18, the first release carrying `baracuda_sort.cuh`, read from its published `.crate`; the comparator text is the same) through 0.1.0-alpha.186 (the last published); fixed in 0.1.0-alpha.188.** Device audit (RTX 4070, sm_89, f32/f64, both orders, `row_len` 4 to 1000, 2000 for `argsort`): before, `SortPlan` 292, `ArgsortPlan` 292 and `MsortPlan` 302 violating rows (all NaN rows for sort/argsort; 12 NaN-free unstable rows for msort); after, 0. The CUB radix path for `row_len > 1024` (`ArgsortPlan` only) was already correct for a positive NaN (the n=2000 case passes before and after) but orders a NaN **with the sign bit set** by bit pattern, below `-inf`: that is a separate defect, NOT fixed here (ROADMAP row E0c). `-0.0` and `+0.0` compare equal in every path (sorted either way). Tests: `tests/sort_nan_audit.rs` (device-gated).

## 0.1.0-alpha.187 - 2026-11-25

`TopkPlan` (f32/f64, block-bitonic, `k <= 64`, `row_len <= 1024`) compared with a comparator that called a NaN "equal to everything", which is not a strict weak order, so the bitonic network could **drop a larger finite value**: `[1, NaN, 9, 2]`, `k = 2`, largest returned values `[2, NaN]` at indices `[3, 1]` (the 9 lost); under any NaN convention that is a wrong selection. Equal values also came out in no defined order (`[3,5,5,1,5,2,4,5]`, `k = 3` returned indices `[1,2,7]`). Both are fixed with one strict total order over (value, index): **NaN is the largest value** (first for `largest`, last for smallest) and **ties come out in ascending index order**, the torch.topk and Fuel CPU convention, now stated in the `TopkPlan` rustdoc and `OP-MATRIX.md`. **Affected published versions: `baracuda-kernels` and `baracuda-kernels-sys` from 0.0.1-alpha.26 (2026-05-18, the first release carrying `baracuda_topk.cuh`; the comparator is unchanged in it) through 0.1.0-alpha.186.** Rows without NaNs and with distinct values were always correct. `KthvaluePlan` (which calls `TopkPlan` with `largest = false`) shared the defect. Reach: within baracuda only `KthvaluePlan` calls `TopkPlan` (the MoE routing path `GgufMmvqBatchedPlan` only reads precomputed `topk_weights`, and the sampling kernels are separate code); an external consumer that feeds a NaN logit or score row to `TopkPlan` (Fuel binds it on CUDA) got a silently wrong index or value. Tests: `tests/topk_nan_ties.rs` (device-gated), red on alpha.186 with Fuel's two vectors and 526 of 576 random NaN/tie rows wrong.

## 0.1.0-alpha.186 - 2026-11-24

`Cuda::lower_kernel` matched `Stmt::Barrier { scope, .. }`, ignoring the barrier kind, and printed `__syncthreads()` for every `Block`-scope barrier. A `BarrierKind::Named` or `NamedArrive` barrier waits for `count` threads, not the block, so the emitted kernel synchronised the wrong thread set (over-synchronisation or a deadlock). **Affected published versions: `baracuda-cuda-emit` 0.47.0, 0.56.5 and 0.56.12** (all carry the same `Stmt::Barrier { scope, .. }` match; 0.45.0 predates the kernel emitter and has none). The named kinds are reachable in 0.56.5 and 0.56.12, whose Unpopped (0.56.1 and later) defines them; in 0.47.0 the Unpopped has only `BarrierKind::Full`, so the defect is present but unreachable there. Fixed in 0.56.13: the lowering is kind-aware, a named barrier lowers to `bar.sync`/`bar.arrive` (id 0 to 15, whole warps, within the block), and any barrier kind the emitter does not lower is refused with a typed error, never printed as `__syncthreads()`. The CPU oracle `unpopped-cpu-c` already refuses named barriers, so only this emitter approximated them. Reach: the only producers of a named barrier in the published sources searched are hand-built IR and Unpopped's own tests; Unpopped's CUDA C frontend (`unpopped-convert` 0.56.12) emits `BarrierKind::Full` only.

## 0.1.0-alpha.185 - 2026-11-24

The three emitter crates carry the Unpopped version they work with (one-version exception) and move to 0.56.12; their `unpopped`, `unpopped-vocab`, `unpopped-convert` and `unpopped-cpu-c` dependencies move to the published `~0.56.12` line. No source change. Supersedes the unpublished `baracuda-cuda-seam` 0.56.6.

## 0.1.0-alpha.184 - 2026-11-24

`baracuda-cuda-seam` (`fireline-grammar`, `fireline-synth`) and `baracuda-seam` (`fireline-announce`) move to FireLine 0.7.0 (strict DVRS reader, contract v4/v5, op_facts; 0.7.0 is on unpopped-vocab `~0.56.0`). No seam source change was needed; `seam_pin` updated to `~0.7`. Measured with `DOCS_RS=1`, no CUDA, no GPU: `cargo check -p baracuda-cuda-seam -p baracuda-seam --all-targets` 0 errors; `cargo test` of both: 17 unit + 4 `seam_pin` and 8 pass; `tools/kiss-ref-diff` `cargo check --locked` ok (its lock needs no change). Not built: the forge/CUDA crates. `baracuda-cuda-seam` goes 0.56.5 -> 0.56.6 (published 0.56.5 requires fireline `~0.6`; emit and parse stay 0.56.5, content unchanged; listed in `changelog.d/self-versioned.txt`).

## 0.1.0-alpha.183 - 2026-11-24

Per CireSnave's one-version exception (an emitter crate keeps the version of the Unpopped it works with), `baracuda-cuda-emit`, `baracuda-cuda-parse` and `baracuda-cuda-seam` are now `0.56.5`, matching `unpopped` 0.56.5 on crates.io (they were 0.47.0 / 0.47.0 / 0.47.1; 0.47.0 is already published with older content, so a republish needs a new number). Changed: each crate's `[package] version`, the three `workspace.dependencies` lines, `Cargo.lock` (exactly those three entries) and `tools/kiss-ref-diff/Cargo.lock` (its `baracuda-cuda-emit` entry, which `cargo check --locked` there rejected before the update). The rest of the project rides the project line (stamped by the gate). Measured with `DOCS_RS=1`, no CUDA, no GPU: `cargo check -p baracuda-cuda-emit -p baracuda-cuda-parse -p baracuda-cuda-seam -p baracuda-kernels-bench --all-targets` ok (not `--workspace`: the other crates do not depend on these three; CI checks the workspace); `tools/kiss-ref-diff` `cargo check --locked` ok. `tools/check-fragment.py` is synced from the portfolio kit (portfolio history 07af9c2, sha256 of the LF text e7d768d3788b; adds `changelog.d/self-versioned.txt` support and the inert amend rule) because #425 needs it now; the sync also belongs in the PM rollout. `changelog.d/self-versioned.txt` lists the three emitter manifests.

## 0.1.0-alpha.182 - 2026-11-23

`unpopped`, `unpopped-vocab`, `unpopped-convert`, `unpopped-cpu-c` go from `~0.47.0` to `~0.56.5`, `fishstringer-slang-*` from `~0.3.0` to `~0.4.3`. `fireline-grammar`/`-synth`/`-announce` go from `~0.5` to `~0.6` (0.6.0 is on unpopped-vocab `~0.56.0`, so one vocab version in the graph). `baracuda-cuda-emit` now emits `Stmt::CopyAsync`'s `valid` (the `cp.async` src-size zero-fill form; `valid` 0 reads nothing and the source place is not evaluated), the `.ca`/`.cg` operator and `.L2::NB` prefetch, and names `Stmt::For`'s `unroll` hint instead of ignoring it with `..`. Measured with DOCS_RS=1 stubs and no CUDA: `-types`, `-kernels-types`, `-cuda-vocab`, `-cuda-parse`, `-cuda-emit` check and test green (emit: 12 kernel_lowering tests incl. 3 new text-level pins of the emitted instruction; no GPU ran; a mutation dropping `valid` fails the new pin). `baracuda-cuda-seam` (17 unit + 4 seam_pin tests, pin updated to ~0.6; no source change needed) and `baracuda-seam` (8) also green under DOCS_RS=1. NOT built: the forge/CUDA crates (`baracuda-kernels-sys`).

## 0.1.0-alpha.181 - 2026-11-23

Adds `tools/instantiation-list.py`, which runs `nvcc -E` on every `.cu` in one kernels-sys directory and prints a TSV of (symbol, launcher, template args, source file, site line), plus a ROADMAP row. Run over `kernels/elementwise` at main 012ec162a: 220 `.cu`, 1515 symbols, 0 duplicates, 12 without a recoverable launcher (affine f16/bf16, prelu); other directories not run. No crate code changes.

## 0.1.0-alpha.180 - 2026-11-23

`docs/gguf-layouts/` holds a compiled nvcc harness (`layout_harness.cu`), its output and a table of `sizeof`/`alignof`/`offsetof` for every field of the eleven GGUF block structs in `baracuda_gguf.cuh` (q4_0, q4_1, q5_0, q5_1, q8_0, q2_K, q3_K, q4_K, q5_K, q6_K, q8_K), for Unpopped's caller-stated `StructLayout`s. Verified by running the harness under nvcc 13.3.33 with a control struct (`{half d; uint8_t qs[16]}`: 18 bytes, `d`@0, `qs`@2) predicted before the run.

CI: the kernel-feature-sets workflow's cudnn step has never run a test: scheduled run 45011473589 built for 61 minutes, then every cudnn test binary died at once with `exit_code -1073741515` (0xC0000135 `STATUS_DLL_NOT_FOUND`: `cudnn64_9.dll` is in `<cuDNN>/bin/<cuda>/x64`, not on the runner PATH), 0 passed, which `xtask` showed as a bare `53` (the NTSTATUS truncated to its low byte). The workflow now puts the newest cuDNN `bin` directory on PATH before that step, and `xtask test-gpu` prints the full code in hex when it does not fit an exit status. Not yet verified on the runner: the next scheduled run is the test.

## 0.1.0-alpha.179 - 2026-11-22

`Error::KernelInternal(1035)` now prints `status code 1035: CUDA runtime error 35 = cudaErrorInsufficientDriver` (a small named table in `baracuda-kernels-types` for the codes `cudaFuncSetAttribute` returns; unknown codes print the bare number, a bare CUTLASS status below 1000 prints as before). Added after self-hosted run 44939649104 failed `tf32_gemm_rcr_sm80_64_64_32` with an unnamed `KernelInternal(1035)`; the test passes 7/7 locally on the same machine and the runner-side cause is not established. Verified by 2 unit tests (35 -> name, unknown code, bare status control) and a mutation (renaming 35's entry fails the test).

`baracuda_cuda_parse::parse_cuda` now accepts `extern __shared__ __align__(alignof(T)) uint8_t smem[];` (issue #420, FlashInfer `sampling.cuh`, 10 kernels): `tree-sitter-cuda` 0.21 rejects it, so the `__align__(..)` span after `__shared__` is blanked to spaces byte for byte (newlines kept) in a copy handed to the parser; offsets and lines still refer to the caller's source, any other source is parsed unchanged. 5 tests (one-line and 3-line split forms, a real-file check of `sampling.cuh`'s declarations, offset preservation, controls), failing before the change; disabling the normaliser fails 3 of them.

Docs: adds `docs/planning/api-freeze/macro-census-unchecked.md` and one line in `tool/expand-features.txt`, closing the api-freeze README's "not checked" list: `baracuda-kernels` (features add 415 items, 0 macro-made), `baracuda-kernels-sys` (features add 369, 119 macro-made, all behind `cudnn`: the `pool_cudnn_facade.rs` `*_pool_*_pair!` wrappers, absent from `items.tsv`), `baracuda-cuvs`, `baracuda-flashinfer` and the `baracuda` facade (no macros). Census tables not regenerated (PM ruling 2026-11-19).

## 0.1.0-alpha.178 - 2026-11-21

R6 review records for the 13 remaining crates (cuda-vocab, cuvs, megatron, transformer-engine, cudf, npp, ozimmu, cutlass-kernels-sys, facade, nvjitlink, build, flashinfer, types-derive); ROADMAP Mamba-1 stale-row fix. Adds `docs/planning/u19/`: a hand-flattened FlashInfer paged decode kernel (f16, d128, group 1) with buffer params plus one scalar struct, and its bitwise harness against the vendored original (sm89, 30 cases, diff_o=0 diff_lse=0). Docs only; no crate code changes.

## 0.1.0-alpha.177 - 2026-11-21

Documentation, licence-header and CI-only; no code or ABI change.

- **Credits and notices:** `baracuda-cutlass-sys/build.rs` credits cudaforge (Guoqing Bao); `baracuda_simt_broadcast_epilogue.h` reproduces NVIDIA's CUTLASS BSD-3-Clause block (v4.2.0, compared against upstream); `baracuda-kernels-sys` `LICENSE-thirdparty.md` gains the Liger and candle rows and pointer lines on `build.rs`/`lib.rs`; `n_blocking_smoke.rs` says only the chunking it exercises is ported from RIKEN-RCCS.
- **Retractions and labels:** G-FA-1 and G-Q8-1 retracted in `PROVENANCE.md`/`VENDOR.md`; version labels SHA-first; the llama.cpp correction note and the `mmvq.cu` launcher count (132) match the files.
- **A2:** nine llama.cpp/ggml/cutf-derived files in `baracuda-kernels-sys` change `SPDX-License-Identifier` from `MIT OR Apache-2.0` to `MIT`; holder lines unchanged.
- **Stamps:** 37 baracuda-written files in the cutlass, cutlass-kernels-sys, cutlass-sys, kernels-sys, tensorrt and transformer-engine-sys crates gain our SPDX line (1 line each; each was skipped only by the provenance-crate rule).
- **CI:** `device-tests.yml` and `device-tests-kernel-features.yml` drop `dtolnay/rust-toolchain` (it installs into the shared RUSTUP_HOME; board 429 stage 2) and print CARGO_HOME/RUSTUP_HOME in a probe step.
- **Verified:** `cargo check` with `DOCS_RS=1` on the touched crates (including tests); `tools/add-spdx-headers.py` dry run: 8 skips left, all intentional.

## 0.1.0-alpha.176 - 2026-11-20

`crates/baracuda-ozimmu-sys/ATTRIBUTION.md` named `RIKEN-RCCS/accelerator_for_ozIMMU` as the source of the Phase 44c patches (`cuda/split.cu`, `cuda/split.hpp`, `cuda/gemm.cu`) and called it MIT-licensed, but reproduced only enp1s0's licence text. It now carries upstream's `LICENSE` verbatim ("Copyright (c) 2024 RIKEN R-CCS", blob 5800728d, unchanged since upstream's first commit) and records that the port commit was not recorded (re-read at upstream HEAD d6462fe4). Also adds R6 API-freeze reviews `docs/planning/api-freeze/r6/{cupti,curand,nvrtc,core,nvshmem,cufile,nvimagecodec,kernels-types}.md` (49, 41, 36, 47, 40, 31, 40 and 76 census rows; counts spot-checked against source). Comment and header lines only, no code change (CireSnave 2026-11-19 ruling "461: A."): 8 files outside any provenance crate get the workspace SPDX line (skipped by the guard only on the word "derived" in own-maths prose); `baracuda-forge` credits Guoqing Bao's cudaforge (Cargo.toml `MIT OR Apache-2.0` at aa77db3 and 336033a, no upstream licence file) on 9 files, SPDX on the 8 modified ones; `baracuda-ozimmu-sys` stamps its 3 ours-only files and credits enp1s0 (MIT 2023) on 11 derived files, plus RIKEN R-CCS (MIT 2024) on the 5 that share RIKEN variant-only lines; `NF4_CODEBOOK` credits the bitsandbytes table. Nothing published, no version change requested.

## 0.1.0-alpha.175 - 2026-11-18

`Graph::edges`, `GraphNode::dependencies` and `GraphNode::dependent_nodes` now truncate the buffer to the count the driver returned on the second call, so a graph that shrank between the size query and the fetch no longer yields null `GraphNode`s. `IvfFlat` build and search now reject a null params pointer from `*_params_create` instead of dereferencing it. Each fix has a unit test that fails with the fix removed (verified by sabotage). Resolves CodeQL alerts #1, #2, #4, #5, #7, #8.

## 0.1.0-alpha.174 - 2026-11-17

Every source file without one gets `// SPDX-License-Identifier: MIT OR Apache-2.0` (`# ` for py/sh/ps1) via `tools/add-spdx-headers.py` (file set mirrors CodeRipper SUP-016, enumerated from `git ls-files`): 1289 of 1292 missing before, 67 after. 58 sit in 8 crates with a NOTICE/ATTRIBUTION/third-party record and 9 more mention "derived from"/"ported from" in their first 60 lines (PM provenance control); all 67 are left for a per-file decision. One line is added at the top of each file (after a shebang), so line numbers in those files move by one; the R6 reviews and the sweep cite lines at a stated ref and are not renumbered. `abi-manifest` check ok and `cargo check` of core, driver, cuda-emit and optim pass; `cargo fmt --all` could not run here (Windows argument length) and the full CI is the check.

New `deny.toml` (fishstringer template; `[licenses.private] ignore` for the unpublished examples crate, `allow-wildcard-paths` for path dev-dependencies) and a `deny` CI job (cargo-deny: advisories, licences, bans, sources); `cargo deny check` at `aaf5c3347` plus these edits: advisories, bans, licences, sources all ok, 2 duplicate-version warnings (`libloading`, `syn`). Registering it as a required context on `main` is the PM's step.

`.coderipper.toml`: the `baracuda-cuda-seam` waiver id `version-consistency` becomes `WSP-010` (CodeRipper 0.47.10: 5 waived, 0 findings before and after; the seam pin is unchanged, it follows Unpopped by the documented exception).

`ROADMAP.md` records the dependency-security row, the SPDX result and the WSP-010 outcome.

## 0.1.0-alpha.173 - 2026-11-16

`docs/planning/api-freeze/r6/{tensorrt,nvjpeg,nvcomp,nvml,nccl}.md`, read from source at `origin/main` `6898c42c9`; each census count matches the source (tensorrt 79, nvjpeg 65, nvcomp 63, nvml 62, nccl 61; the earlier "59" for nccl was the `stable` count only). Findings per crate: 12, 13, 9, 11, 13. Headlines: tensorrt `Dims` public fields break the rank invariant and `PluginLibraryHandle` is `Copy`; nvjpeg and nccl have safe decode/collective functions that never check buffer length against the count; nvml documents a refcounted shutdown that does not exist; nvcomp is a raw FFI pass-through with a README example naming a type that does not exist. Every crate has unused dependencies and README drift; nvjpeg, nvml and nccl have 0 `SAFETY` comments. Documentation only: nothing built or run, no code changed; vendor behaviour is "not checked" throughout. Four of the five were drafted by subagents; counts spot-checked against source by the lane (nvjpeg unsafe/SAFETY/tests, nccl unsafe/SAFETY, nvml shutdown, nvcomp unsafe fn).

Also: `api-freeze/README.md` records `baracuda-optim::distributed` as experimental and outside the freeze (12 rows still `class = stable`; no classifier change), and `r6/kernels-bench.md` now says the census class is `internal`.

## 0.1.0-alpha.172 - 2026-11-16

Docs only: nothing built or run, no code changed. `docs/planning/api-freeze/r6/{tensorrt-builder,cufft,cusparse}.md`, each read from source (10, 12 and 10 findings; the three crates' census counts match the source). Headlines: 16 safe `Layer` setters of tensorrt-builder `static_cast` to a layer kind with no check; safe `exec_*` in cufft take buffers with no length check against the plan, and `PlanMany::new` reads unchecked slices; cusparse descriptor constructors document but do not check their extents, and its SpSV/SpSM analysis workspace is borrowed for one call (from memory of NVIDIA's documentation, not checked). Every "undefined behaviour from safe code" claim is read, not run.

Census: `tool/expand-features.txt` now expands `baracuda-tensorrt-builder` and `baracuda-tensorrt` with `shim`; the default-feature expansion had dropped the builder's 9 `trt_enum!` enums and 72 variants. 22,528 -> 22,609 rows, `stable` 10,183 -> 10,264, `baracuda-tensorrt-builder` 99 -> 180; all 75 crates re-expanded, the only change against the committed tables is those 81 rows; `tool/census-macro-test.py.txt` fails on the old census. Eleven other feature-gated crates expanded feature-on added 0 rows (not checked: kernels, kernels-sys, cuvs, flashinfer, the facade).

Docs only: internal review records updated for barrier statements and `WgmmaWait`. Nothing lowered them at that time; NVIDIA-only lowering is allowed, other targets must decline.

CI config (`.coderipper.toml`): two SEC-012 waivers with reasons (`Member::token` in baracuda-cuda-vocab; the token counters in `perrow_spec_sampling.rs`, both false positives of a name-based rule) and `none = ["pure"]` for EFX-001 (no component is declared pure). Checked locally with coderipper 0.47.5, the pinned version: `check SEC-012` reports no findings (2 waived), `check EFX-001` reports 0 sites by declaration.

## 0.1.0-alpha.171 - 2026-11-16

baracuda-optim, from the R6 review (findings 3, 6, 7) as ruled by the PM:

- New `TensorListMut`, built with `TensorListMut::from_buffers` from `&mut DeviceBuffer`. Every step takes `&mut TensorListMut` for the tensors it writes (parameters, moments, momentum, LAMB scratch) and `&TensorList` for gradients. `TensorList::new_mut` is removed. A read-only list where a written one is needed, and the same buffer in two lists of one call, are now compile errors (it was possible to write through a shared borrow). `DistributedAdamStepPlan::step` follows.
- `AdamConfig`, `SgdConfig` and `LambConfig` are `#[non_exhaustive]`: build from `Default` and assign fields (a struct expression, even with `..Default::default()`, no longer compiles outside the crate).
- `AdamParamDtype::adam_ffi` and `SgdParamDtype::sgd_ffi` take a token only this crate can build, and the field of `AdamFfi` / `SgdFfi` is crate-private, so the shim entry points are no longer reachable from outside.
- ROADMAP Phase 58 gets a tracked list of the distributed plan's open items (sharding, all-gather send pointer, aliasing, multi-rank run).

Verified: 3 new `compile_fail` doctests (each compiles on the previous API, so each guards the change by reasoning; the old tree was not re-run for these) and the README doctest run without a GPU; the 7 device-test files were migrated and type-checked (`cargo check --tests --features device-tests,sm80,distributed_optim`), not run.

## 0.1.0-alpha.170 - 2026-11-16

Move the portfolio workflow pin to coderipper c72a6e03 (0.47.5, was 0.43.49) and migrate the renamed rule id in `.coderipper.toml` (`version-consistency` -> `WSP-010`, 4 waivers). PIN-MOVE-0.47.5.

## 0.1.0-alpha.169 - 2026-11-16

baracuda-cusolver, from the R6 review (docs/planning/api-freeze/r6/cusolver.md, findings 1, 2, 5, 8, 9). Behaviour that changes:

- `getrf`, `getrs`, `geqrf`, `potrf`, `potrs`, `gesvd`, `syevd`, `orgqr`, `ormqr` and `potri` check each matrix argument against LAPACK's rule for it (`lda >= max(1, rows)`, `len >= lda * (cols - 1) + rows`; `gesvd`'s `U`/`V^T` by `jobu`/`jobvt`) and return `INVALID_VALUE` before any cuSOLVER call. Nothing else is checked (`ipiv`, `tau`, `w`, `s`, `info`, Jacobi, batched, `gels`, multi-GPU): that stays the caller's contract until the NVIDIA documentation can be read.
- The 12 `#[doc(hidden)]` members of `SolverScalar` take a token that cannot be built outside the crate, so `<f32 as SolverScalar>::getrf(..)` no longer compiles outside it.
- `Op` is `#[non_exhaustive]`.
- README and crate docs no longer claim `Xgeqrf`, `Xpotrf`, `Xsyevd` or a "full Rf API"; the `Cargo.toml` description no longer says "dense LU factorization at v0.1"; `gesvd` documents `rwork` correctly.
- Removed the unused dependencies `thiserror` and `baracuda-cuda-sys`.
- `sgetrf` / `sgetrs` kept as convenience wrappers.

## 0.1.0-alpha.168 - 2026-11-16

Waive `version-consistency` for `baracuda-cuda-seam`, which carries the Unpopped MAJOR.MINOR (0.47.1) like `baracuda-cuda-emit` and `baracuda-cuda-parse`; #395 repinned it without the waiver, so the portfolio job reports a High finding for it.

## 0.1.0-alpha.167 - 2026-11-16

baracuda-optim, from the R6 review (docs/planning/api-freeze/r6/optim.md, findings 1, 2, 4, 5, 8, 9). Calls that used to launch, or return `Ok(())` with wrong results, now return an error:

- `AdamStepPlan::step_with_f32_state`, `SgdStepPlan::step` and `SgdStepPlan::step_with_f32_momentum` compared tensor counts only; they now compare every tensor's element count (`Error::LengthMismatch`), as `AdamStepPlan::step` and `LambStepPlan::step` already did. `LambStepPlan::step` also compares `u_scratch_tensors`.
- `AdamStepPlan::<f16/bf16>::step` and `SgdStepPlan::<f16/bf16>::step` take half-precision moments that the shim reads as `f32`; they now return `Error::InvalidArgument` (use `step_with_f32_state` / `step_with_f32_momentum`).
- With `bias_correction`, a `step_index` below 1 (the shim divided by `1 - beta^0 = 0` and wrote NaN) returns `Error::InvalidArgument`.
- `TensorList::new` / `new_mut` return `Error::InvalidArgument` for a tensor over `i32::MAX` elements instead of wrapping in a release build.
- `DistributedAdamStepPlan` is documented as experimental and outside the API freeze; its ZeRO-1 claims (README, ROADMAP Phase 58, module docs) are corrected: the optimizer state is not sharded.
- The crate README example now compiles (it is a doctest) and uses the real API.

Verified: 4 new unit tests and the README doctest run without a GPU (the doctest fails on the old README); 4 new device tests in `tests/step_validation.rs` guard the step-function behaviour and were compiled, not run (GPU work is off until the Defender fix).

## 0.1.0-alpha.166 - 2026-11-16

R6 API-freeze review of baracuda-optim: 85 rows, 10 findings (count-only validation in 4 of 6 safe step functions, unenforced f32 moment type on half plans, unvalidated step index, closed config structs, distributed plan contradicts its docs).

## 0.1.0-alpha.165 - 2026-11-16

R6 API-freeze review of baracuda-cusolver: 95 rows, 10 findings (unchecked dimensions in safe fns, hidden-but-callable SolverScalar members, size_of dispatch, vendor types in the API, doc drift, 2 unused dependencies).

## 0.1.0-alpha.164 - 2026-11-16

Declare the ARC-003/004/006/007/012 inputs in `.coderipper.toml` so those five rules run instead of reporting "not run" (which fails the portfolio job). Policy components: baracuda-types, baracuda-cuda-vocab; infrastructure: the 29 `-sys` crates and baracuda-driver; composition root: the `baracuda` facade; API budgets 130 and 50; owned data: the PyTorch baseline JSON of baracuda-kernels-bench.

## 0.1.0-alpha.163 - 2026-11-15

ci: `.coderipper.toml` declares `baracuda-kernels-bench` a `[[skip_member]]` while `nvcc` is absent, so the advisory portfolio job no longer fails on OPS-011 (the bench binary cannot link on a runner without nvcc). No code change.

## 0.1.0-alpha.162 - 2026-11-15

docs: API-freeze census applies the `-sys` -> `vendor-mirror` rule before the private-module re-export escape (130 rows moved out of `stable`: `baracuda-cuvs-sys` 102, `baracuda-tensorrt-sys` 28) and expands `baracuda-cuvs-sys` with its `cuvs` feature so the 19 macro-generated `Cuvs` rows are counted. Adds `tool/classify-test.py.txt` (fails on the old order) and `tool/expand-features.txt`. No code change.

## 0.1.0-alpha.161 - 2026-11-15

docs: R6 public-API-freeze review of `baracuda-cuvs-sys` (102 census rows, 9 findings; the census misses 19 macro-generated rows behind the `cuvs` feature and mis-classes 130 `-sys` rows as `stable`). No code change.

## 0.1.0-alpha.160 - 2026-11-15

docs: R6 public-API-freeze review of `baracuda-cutensor` (103 census rows, 10 findings). No code change.

## 0.1.0-alpha.159 - 2026-11-15

docs: API-freeze census classes every `publish = false` crate with no published dependent as `internal` (4 of 77 packages, 173 rows: `baracuda-bench-stats` 58, `baracuda-kernels-bench` 115), so `stable` drops 10,486 to 10,313 and the freeze scope is the published surface. Adds `tool/internal-crates.py.txt` and a third `classify.py` argument. No code change.

## 0.1.0-alpha.158 - 2026-11-15

docs: R6 public-API-freeze review of `baracuda-kernels-bench` (115 census rows, 9 findings); recommends classing it `internal` since the crate is `publish = false`. No code change.

## 0.1.0-alpha.157 - 2026-11-15

`baracuda-cuda-seam` (`fireline-grammar`, `fireline-synth`) and `baracuda-seam` (`fireline-announce`) move from `~0.4` to `~0.5` (fireline 0.5.0). The crates read no contracts, so nothing else changes. `baracuda-cuda-seam` is 0.47.1 (emitter crates carry their own version). `cargo test --locked -p baracuda-cuda-seam -p baracuda-seam --all-features` passes.

## 0.1.0-alpha.156 - 2026-11-15

The `docs/planning/api-freeze` extractor now adds items that only exist after macro expansion (`rustc -Zunpretty=expanded`, default features, `tool/expand.sh.txt`), and its `doc-hidden` flag now requires exactly `#[doc(hidden)]` (it also matched doc comments containing the word "hidden"). `items.tsv`, `per-crate-summary.tsv` and `crates-scanned.tsv` are regenerated at the current main: 10,565 listed rows (481 from macros) against 9,996, `doc-hidden` 56 against 62. README section 0 lists which R6 reviews' row counts changed (runtime, cutlass, cuda-emit/seam, cvcuda, kernels-sys) and corrects R6 `kernels-sys` finding 1 (the extern surface is classified `stable-c-abi`, not missing). Docs and tool source only; no crate code, version or lockfile change.

## 0.1.0-alpha.155 - 2026-11-15

Adds `docs/planning/api-freeze/r6/cvcuda.md`: the R6 public-API-freeze review of `baracuda-cvcuda` at `f7662ec1`. Seven findings, chiefly that 42 `simple_op!` macro-generated public operator structs are absent from the census (the extractor does not expand macros), 62 `pub unsafe fn submit` taking a raw `*mut c_void` stream, and untyped `i32`/`u32` codes in `Tensor::new` and `Threshold::new`. Docs only; no code, version or lockfile change. Verified by grep and read, no build.

## 0.47.1 - 2026-11-15 (`baracuda-cuda-seam`)

- Repins `fireline-grammar` and `fireline-synth` to ~0.5 (fireline 0.5.0 makes `read_contract` take `&dyn OpFactSource` and `&dyn DtypeSource`; the seam crates read no contracts, so this is a pin-only change). `baracuda-seam` (lockstep alpha) repins `fireline-announce` to ~0.5. The seam tests (21) pass against fireline 0.5.0.

## 0.1.0-alpha.154 - 2026-11-15

Adds `docs/planning/api-freeze/r6/cutlass.md`: the R6 public-API-freeze review of `baracuda-cutlass` at `daa4c795`. Eight findings, among them 56 public fields on 9 struct-literal-constructed descriptor and args structs with no `#[non_exhaustive]`, a single-variant `GroupedScheduleMode` whose doc plans a second variant, and `Error` re-exported from `baracuda-kernels-types` so the census `enum Error` row is stale. Docs only; no code, version or lockfile change. Verified by grep and read, no build.

## 0.1.0-alpha.153 - 2026-11-15

`baracuda-types`: `Half` and `BFloat16` derived `PartialEq`, `Eq` and `Hash` on the raw bits while `PartialOrd` compared as `f32`, so `NAN == NAN` was true yet `partial_cmp` was `None`, and `+0.0 == -0.0` was false yet `partial_cmp` was `Some(Equal)` (the `PartialOrd` contract was broken). `==` is now IEEE 754 equality through `f32`, like `f32` and the `half` crate: `NaN != NaN`, `+0.0 == -0.0`. `Eq` is removed (NaN is not equal to itself); `Hash` stays, normalised so `-0.0` hashes like `+0.0`.

**Affected:** code that compares `Half`/`BFloat16` with `==` and relied on `NAN == NAN` or on `+0.0 != -0.0`; code that uses either type where `Eq` is required (a `HashMap`/`HashSet` key, `Eq`-bounded generics, `#[derive(Eq)]` on a struct holding one). No use of that kind exists in this workspace.
**Fix:** compare bits with `a.to_bits() == b.to_bits()` where you need bit identity; for a map key, key on `to_bits()`; drop `Eq` from derives on containing structs.

New `tests/eq_ord_consistency.rs` (5 tests) asserts `==` and `partial_cmp` agree for NaN and signed zero, and that `Hash` agrees with `==` for signed zero.

## 0.1.0-alpha.152 - 2026-11-15

Adds `docs/planning/api-freeze/r6/types.md`: the R6 public-API-freeze review of `baracuda-types` at `edd7ae72`. Eight findings, among them `Half`/`BFloat16` deriving bit-equality `Eq`/`Hash` while `PartialOrd` compares as `f32` (confirmed by a compiled test: `NAN == NAN` but `partial_cmp` is `None`; fixed in #391), two unsealed `unsafe trait`s, `KernelArg` returning `*mut` from `&self`, and `DeviceRepr` owned by `unpopped-vocab`. Docs only; no code, version or lockfile change. Verified by grep and read, no build.

## 0.1.0-alpha.151 - 2026-11-15

`Cargo.lock` only: the three fireline crates move 0.4.0 -> 0.4.2 (the `~0.4` pins in `baracuda-cuda-seam` and `baracuda-seam` already accept it, so no manifest or published-version change). `cargo test --locked -p baracuda-cuda-seam -p baracuda-seam -p baracuda-cuda-emit --all-features` passes. fishstringer-slang-emit/-parse are already at 0.3.0 (latest).

## 0.1.0-alpha.150 - 2026-11-15

`baracuda-cuda-emit` and `baracuda-cuda-parse` dev-dependencies `fishstringer-slang-emit` / `-parse` move from `~0.2.0` to `~0.3.0` (0.3.0 makes `Slang::lower_kernel` buffers strided views with a `params_block`). Tests only; no library code change. `cargo test --locked -p baracuda-cuda-emit -p baracuda-cuda-parse --all-features` passes. Note: `fishstringer-slang-parse` 0.3.0 requires Rust 1.90 (dev-dependency only).

## 0.1.0-alpha.149 - 2026-11-15

Adds `docs/planning/api-freeze/r6/forge.md`: the R6 public-API-freeze review of `baracuda-forge` at `25d4baeb`. Eight findings, among them 0 `#[non_exhaustive]` on a 10-variant `Error` and three structs with 12 public fields, a serde-derived `BuildCache` whose format is an on-disk contract, and a census `reach` column that reads `private-mod` for 118 of 126 rows although every type is re-exported. Docs only; no code, version or lockfile change. Verified by grep and read, no build.

## 0.1.0-alpha.148 - 2026-11-15

Adds `docs/planning/api-freeze/r6/kernels-sys.md`: the R6 public-API-freeze review of `baracuda-kernels-sys` at `c8df7e3e`. Seven findings, chiefly that the census rows cover about 1% of the public function surface (57 fn-like rows against 5,593 `pub fn` by grep) and that its line numbers are stale. Docs only; no code, version or lockfile change. Verified by grep and read, no build.

## 0.1.0-alpha.147 - 2026-11-14

**BREAKING** (`baracuda-cuda-emit`, who: any launcher built for the stage-1 `lower_kernel` signature, i.e. Fuel's kernel launcher). `Cuda::lower_kernel` now lowers a whole kernel (U20 stages 2 and 3). ABI "B": the kernel takes its pointers `p0..` and then one by-value struct `Args_<kernel> a` laid out exactly as `KernelInterface::params_block` (per buffer `b<i>_shape[R]`, `b<i>_stride[R]`, `b<i>_base`; per scalar `s<i>`), with a `static_assert` on its size and alignment, rank at most 4 and at most 4096 bytes of arguments. Migration: build and pass that block at launch; read the layout from `KernelInterface`. Lowered: Let, Load, Assign, Store, If, For, While, Break, Continue, Return, block `Barrier`, static shared allocations, arithmetic, comparisons and casts on f32, f64, i32, u32, i64 (out-of-range indices trap); `CopyAsync`, `AsyncCommit`, `AsyncWait` as `cp.async` (sm_80 or newer, guarded by `#error`, an NVIDIA-only note in the source and module docs); subgroup-scope `Collective` (shuffle, vote, broadcast, reduce, scan). Everything else is declined by name (block-scope collectives, `CollectiveTuple`, float Max/Min, masked access, atomics, Fence, Mma).

Repins `unpopped`, `unpopped-vocab`, `unpopped-cpu-c` and the new `unpopped-convert` to ~0.47.0, `fireline-synth`, `-grammar`, `-announce` to ~0.4 (0.4.0) and the `fishstringer-slang` dev-dependencies to ~0.2.0. `baracuda-cuda-emit`, `baracuda-cuda-parse` and `baracuda-cuda-seam` are 0.47.0 (they follow the Unpopped MAJOR.MINOR; their CHANGELOG entry is separate). `baracuda-cuda-parse` and the emitter's `convert` feature import from `unpopped_convert::` instead of `unpopped::convert::`. Structure keys are sk8, so the emit goldens changed in the comment line only.

Verified: `cargo test -p baracuda-cuda-emit -p baracuda-cuda-parse -p baracuda-cuda-seam -p baracuda-seam --all-features` 509 passed, 0 failed; clippy, rustfmt, abi-manifest ok; `cargo publish --workspace --dry-run --no-verify` packaged 73 crates. Not run: a device run of lowered kernels.

## 0.1.0-alpha.145 - 2026-11-14

Adds `docs/planning/api-freeze/r6/cudnn.md`: the R6 public-API-freeze review of `baracuda-cudnn` at `fdfb1715`. Eight findings, among them 0 `#[non_exhaustive]` on 19 enums, 17 `unsafe impl Send` with no stated invariant, and 17 `as_raw` methods that put the sys crate's types in the public API. Docs only; no code, version or lockfile change. Verified by grep and read, no build.

## 0.1.0-alpha.146 - 2026-11-14

Adds `docs/planning/api-freeze/r6/cublas.md`: the R6 public-API-freeze review of `baracuda-cublas` at `fdfb1715`. Eight findings, among them 0 `#[non_exhaustive]` on 5 enums, a documented `Send` on `Handle` that looks wrong by reading (`Arc<HandleInner>` where only `HandleInner` is `Send`), and 28 `#[doc(hidden)]` raw methods on sealed public traits. Docs only; no code, version or lockfile change. Verified by grep and read, no build.

## 0.1.0-alpha.144 - 2026-11-14

Adds `docs/planning/api-freeze/r6/runtime.md`: the R6 public-API-freeze review of `baracuda-runtime` at `b931ce59`. Seven findings, among them no `#[non_exhaustive]` on 4 enums or on the 22-field `DeviceProperties`, 59 public `unsafe` functions (all with a `# Safety` section), and 30 of 38 public type names shared with `baracuda-driver`. Docs only; no code, version or lockfile change. Verified by grep and read, no build.

## 0.1.0-alpha.143 - 2026-11-14

Adds `docs/planning/api-freeze/r6/driver.md`: the R6 public-API-freeze review of `baracuda-driver` at `8fae2fb9`. Eight findings, among them no `#[non_exhaustive]` on 9 enums, 72 public `unsafe` functions (all with a `# Safety` section), public unsafe traits that are not sealed, and an `async` feature that gates nothing. Docs only; no code, version or lockfile change. Verified by grep and read, no build.

## 0.1.0-alpha.142 - 2026-11-14

R6 public-API freeze review of `baracuda-cuda-emit`, `baracuda-cuda-parse` and `baracuda-cuda-seam` (25 census rows, 7 findings; the census predates `extern_asm`). Docs only; no code change.

## 0.1.0-alpha.141 - 2026-11-13

ROADMAP: the 2026-10-28 hold on new CUDA parser/emitter features is superseded (CireSnave 2026-11-12, 2026-10-25 and board 434 C, as relayed by the PM); the kernel-layer emitter (`Cuda::lower_kernel`, row U20) is scheduled as three staged PRs. Docs only; no code change.

## 0.1.0-alpha.140 - 2026-11-13

R6 public-API freeze review of the `baracuda-kernels` `shape_layout` family (324 census rows, 8 findings). Docs only; no code change.

## 0.47.0 - 2026-11-14 (`baracuda-cuda-emit`, `baracuda-cuda-parse`, `baracuda-cuda-seam`)

- **BREAKING** (`baracuda-cuda-emit`): `Cuda::lower_kernel` lowers a kernel to CUDA C (U20 stages 2 and 3): the by-value argument block ABI (`Args_<kernel>`, layout exactly `KernelInterface::params_block`), memory and control statements, static shared allocations, block barriers, `cp.async` copy/commit/wait (sm_80+, NVIDIA-only note in the source) and subgroup collectives. Everything else is declined by name. A launcher built for the stage-1 signature must pass the argument block.
- Repins `unpopped`, `unpopped-vocab`, `unpopped-cpu-c` to ~0.47.0 (the emitter, parser and seam follow the Unpopped MAJOR.MINOR). `baracuda-cuda-parse` and the emitter's `convert` feature move from `unpopped::convert` to the new `unpopped-convert` crate (import path `unpopped_convert::`). `baracuda-cuda-seam` and `baracuda-seam` require `fireline-synth`, `fireline-grammar` and `fireline-announce` ~0.4.

## 0.45.2 - 2026-11-14 (`baracuda-cuda-emit`)

- Repins `unpopped`, `unpopped-vocab` and `unpopped-cpu-c` to 0.45.17 (the emitter follows the Unpopped line it builds against). No code change; `cargo test -p baracuda-cuda-emit` passed on the same tree (333 library tests and the integration tests).

## 0.45.1 - 2026-11-14 (`baracuda-cuda-emit`)

- `Cuda::lower_kernel` (ROADMAP U20, stage 1 of 3): the CUDA backend now runs `check_kernel` and lowers a kernel with no statements to an `extern "C" __global__` signature with an empty body (`T*` per buffer, `const T*` for a read-only one, `T` per scalar). Everything else stays a typed `LowerError::UnsupportedKernel` by name: the first statement of a non-empty body, a launch shape, an allocation, a result local, a packed local, an element type outside the CUDA table. Before this the backend declined every kernel through the trait default. None of `AsyncWait`, `CopyAsync`, `AsyncCommit`, `Collective` is lowered yet (stage 3, board 434 C). No existing output changes: the 333 library tests and the other emit test files pass unchanged.

## 0.45.0 - 2026-11-14 (`baracuda-cuda-emit`, `baracuda-cuda-parse`, `baracuda-cuda-seam`)

- **Breaking:** the emitter, parser and seam crates move to Unpopped 0.45.12: `unpopped`, `unpopped-vocab` and `unpopped-cpu-c` 0.43.2 -> 0.45.12, and `baracuda-cuda-seam` to `fireline-synth ~0.2` (was `~0.1`; `fireline-grammar` stays `~0.1`). A consumer must resolve one copy of each in its graph. MAJOR.MINOR of the three crates follow the Unpopped release (versioning exception above); the workspace `0.1.0-alpha.N` crates are unchanged.
- The dev-dependencies `vulkane-slang-emit` / `vulkane-slang-parse` (deprecated, they re-export FishStringer and still pulled Unpopped 0.43.2) are replaced by `fishstringer-slang-emit` / `fishstringer-slang-parse` 0.1.0; four test imports follow. `tools/kiss-ref-diff` is repinned to 0.45.12.
- No library source change was needed. The Unpopped statements added in 0.45 (`CopyAsync`, `AsyncCommit`, `AsyncWait`, `Collective`) are not lowered by this release; that is a separate change (board 434 C).

## 0.1.0-alpha.139 - 2026-11-13

R6 public-API freeze review of the `baracuda-kernels` `segment` family (368 census rows, 6 findings). Docs only; no code change.

## 0.1.0-alpha.138 - 2026-11-13

R6 public-API freeze review of the `baracuda-kernels` `quantize` family (628 census rows, 7 findings). Docs only; no code change.

## 0.1.0-alpha.137 - 2026-11-13

R6 public-API freeze review of the `baracuda-kernels` `pool` family (390 census rows, 8 findings). Docs only; no code change.

## 0.1.0-alpha.136 - 2026-11-13

Adds `docs/planning/api-freeze/r6/loss.md`: the R6 public-shape review of the 726 `loss` census rows at origin/main 3e04bc56. Findings: none of the 41 plans has a public `can_implement`; `CtcLossCudnnPlan` holds cuDNN state in `Cell`s with a three-method workspace API; `#[non_exhaustive]` on 2 of 41 descriptors; `aux_element` is `I64` for three index-target losses and `None` for `Nll` and `CrossEntropy` which also take `i64` targets; `ignore_index` only on fused linear cross-entropy; four rows are classed `doc-hidden` in the census though the source has no `#[doc(hidden)]`. No code change. Probe-based (greps over all 22 files, a few reads), not a line read of every body; nothing executed.

## 0.1.0-alpha.135 - 2026-11-13

Records the targets baracuda generates code for and whether any carries an instruction that schedules asynchronously: only NVIDIA `cp.async` in hand-written and vendored kernels, none in `baracuda-cuda-emit`, no non-NVIDIA target. Board 434: lowering for NVIDIA is permitted; non-NVIDIA targets decline by name. No code change.

## 0.1.0-alpha.134 - 2026-11-13

Adds `docs/planning/api-freeze/r6/linalg.md`: the R6 public-shape review of the 295 `linalg` census rows at origin/main 3e04bc56. Findings: none of the 15 plans has a public `can_implement`; workspace size is a cached `Cell` (0 until first use, 0 for batched) with an ignored `_stream` parameter; `run` is defined per concrete dtype; `handle_init` is a `#[doc(hidden)] pub mod` with no census rows; no `#[non_exhaustive]`; `WY_NB` is a public const mirrored in a CUDA header; three bare `unreachable!()` were not traced. No code change. Probe-based (greps over all 17 files, a few reads), not a line read of every body; nothing executed.

## 0.1.0-alpha.133 - 2026-11-13

Adds `docs/planning/api-freeze/r6/image.md`: the R6 public-shape review of the 276 `image` census rows at origin/main df7eed36. Findings: `#[non_exhaustive]` only on the `interpolate` pair (`GridSampleDescriptor` has no mode or padding field to grow into); `InterpolateMode` publishes five reserved modes that `select` rejects; extents are named `i32` fields and float parameters mix `f32` and `f64`; `aux_element` is set on `Nms` and the two `RoiPool` plans. All 12 plans have `can_implement` and none panics outside tests. No code change. Probe-based (greps over all 12 files, descriptor reads), not a line read of every body; nothing executed.

## 0.1.0-alpha.132 - 2026-11-13

Adds `docs/planning/api-freeze/r6/elementwise.md`: the R6 public-shape review of the 353 `elementwise` census rows at origin/main b8c1b377. Findings: `PReluPlan` and `PReluBackwardPlan` have no public `can_implement` (the other 18 plans do); no descriptor is `#[non_exhaustive]`; the five non-test `expect` calls are guarded by `can_implement`/`select`; the supported unary op set is a runtime check; the `unary.rs` module doc ("only Neg on f32") is stale. No code change. Probe-based (greps over all 20 files, a few reads), not a line read of all of it; nothing executed.

## 0.1.0-alpha.131 - 2026-11-13

Adds `docs/planning/api-freeze/r6/conv.md`: the R6 public-shape review of the 371 `conv` census rows at origin/main 446aa5d6. Findings: none of the nine plans has a public `can_implement`; the six cuDNN plans keep handles and descriptors in `Cell`s (so, by reading, not `Send`/`Sync`) and expose `run_fw`/`run_bw_data`/`run_dw` and a workspace accessor that is `0` until first use; `#[non_exhaustive]` on the six conv descriptors only; the algorithm picker is public on `Conv2dPlan` alone. No code change. Probe-based (greps over all nine files, full reads of `conv2d.rs` pieces), not a line read of every file; nothing executed.

## 0.1.0-alpha.130 - 2026-11-13

Adds `docs/planning/api-freeze/r6/attention.md`: the R6 public-shape review of the 716 `attention` census rows at origin/main 4081d9ba. Findings: three backward plans (selective scan, SSD chunk scan, hyper-connection) have no public `can_implement`; `#[non_exhaustive]` is on 7 descriptors and enums and absent on the rest (the census column marks only 5); five kernel-limit consts are public; `HyperConnectionPlan` has a training mode only by construction. No code change. Probe-based (greps over every file plus full reads of the backward plans), not a line read of all 25 files; nothing executed.

## 0.1.0-alpha.129 - 2026-11-12

Moves the advisory `portfolio` job in `.github/workflows/ci.yml` from coderipper `ee9c3950` (installs 0.9.24, before the ARC and MOD rules) to `33cc3b7e` (ciresnave/coderipper#307, installs 0.43.49), the pin the PM named (not checked against the other repos). The job is advisory and not a required status; the caller passes nothing else, and the reusable workflow's inputs (`runs-on`, `timeout-minutes`) are unchanged. No code change. Not verified until CI runs on this PR: whether the newer rule set finishes inside the job's default 30-minute timeout on a workspace of 77 crates (the MOD rules took about 7 minutes each over `--workspace` locally).

## 0.1.0-alpha.128 - 2026-11-12

Declares the workspace architecture in `.coderipper.toml` (77 crates in six layers, matching `ARCHITECTURE.md`; ARC-001 and ARC-002 now run and find 0 violations and 0 cycles over 278 edges), waives the three non-Info findings and one ARC-005 Info with owner and removal condition, and adds `docs/planning/arc-mod-programme.md` with the baseline (83 MOD findings), the scheduled rows and a ratchet proposal. No code change. Verified with coderipper 0.43.20: ARC-001/002/005 on the root, MOD-002 on `-p baracuda-driver`, MOD-005 on `-p baracuda-kernels-sys`.

## 0.1.0-alpha.127 - 2026-11-12

Adds `docs/planning/api-freeze/r6/sort.md`: the R6 public-shape review of the 268 `sort` census rows at origin/main 8a3414f0. Findings: `HistogramddPlan` can never be constructed yet its 16 rows are `stable`, `SORT_MAX_ROW` is exceeded by `ArgsortPlan`, `TOPK_MAX_K` means two things, rank-2 and `i32` indices fixed in the types, mixed `i32`/`i64` extents, narrow dtypes, two scratch conventions. No code change. Verified by reading the sources and grepping each `run` for `can_implement`.

## 0.1.0-alpha.126 - 2026-11-12

Adds `docs/planning/api-freeze/r6/norm.md`: the R6 public-shape review of the 235 `norm` census rows at origin/main 3713ab29. Findings: `InstanceNorm*` has no public `can_implement` and its `select` (and the public `num_channels()` of four descriptors) can index out of bounds on `channel_axis >= N`, `channel_axis` accepts only 1, rank bounds 2..=8 vs 1..=8, three spellings of the saved statistics, differing affine flags, instance-norm `sku()` reports GroupNorm. No code change. Verified by reading the sources and grepping each `run` for `can_implement`; the panic was read, not executed.

## 0.1.0-alpha.125 - 2026-11-12

Adds `docs/planning/api-freeze/r6/gemm.md`: the R6 public-shape review of the 217 `gemm` census rows at origin/main 3713ab29. Findings: stale `mod.rs` doc, only 2 of 9 descriptors `non_exhaustive`, i32/usize extent types, sparse24 field order and AWQ/Marlin naming, cutlass types re-exported through `IntGemmPlan`, inconsistent `m == 0` handling, `repack` error type, feature-gated `run`. No code change. Verified by reading the sources and grepping each `run` for `can_implement`.

## 0.1.0-alpha.124 - 2026-11-12

- **Fix: the `last_page_len` contract of `PagedKvAppendPlan` / `baracuda_kernels_flashinfer_paged_kv_append_decode_*` is now documented as upstream FlashInfer defines it, and the smoke tests check it.** Upstream (`flashinfer-ai/flashinfer` `eee0d75f`, `flashinfer/page.py` `append_paged_kv_cache`, Note: "`kv_indices`, `kv_indptr`, `kv_last_page_len` has incorporated appended k/v") and the vendored `AppendPagedKVCacheDecodeKernel` (`page.cuh`, byte-identical to upstream) take `last_page_len[b]` **counting the new token**, in `[1, page_size]`: the token goes to slot `last_page_len[b] - 1` of the request's last page (`seq_len = (pages - 1) * page_size + last_page_len`; `0` would underflow). Our `paged_kv_append.rs` header, the `last_page_len` field doc and the launcher comment said the opposite ("increment `last_page_len` by 1 *after* the call"), so a caller following them overwrote its last existing token and never wrote the new one. **The wrong side was ours; the kernel was not touched.**
- **Tests (`crates/baracuda-kernels/tests/paged_kv_append_smoke.rs`).** Red first, on an NVIDIA GeForce RTX 4070 Laptop GPU with the fixed `fastdiv.cuh`: `paged_kv_append_f32_basic` failed with `k mismatch got=0 want=0.0699` (the kernel wrote slot 2, the test expected slot 3), and `paged_kv_append_f16_runs_to_completion` / `_bf16_` failed with launcher status 3 (`Unsupported`) because they used `head_dim` 32 (supported: 64, 128, 256), so they had never run to completion. Replaced by three generated tests (f32, f16, bf16): six requests per page size (16 and 12) covering "3 existing + 1 new" (slot 3), the first slot (`last_page_len` 1), the last slot (`page_size`) and single-page requests, shuffled physical pages, and a comparison of the whole K and V caches against the expected contents (the new key/value at slot `last_page_len - 1`, the sentinel everywhere else). The kHND layout is now stated correctly in the file header (it said NHD).
- No API or behaviour change. Callers that followed the old doc must pass `last_page_len` including the new token.

## 0.1.0-alpha.123 - 2026-11-12

- **`scripts/gpu-run-mutex.ps1`, `scripts/test-gpu-run-interleave.ps1` and `scripts/test-gpu-run-mutex-acl.ps1` no longer start with a UTF-8 BOM** (PM 2026-11-12, from Fuel's repo guard: a BOM only where Windows PowerShell 5.1 needs it, i.e. for non-ASCII text). Checked per file: 0 non-ASCII bytes in each. `scripts/gpu-run.ps1` keeps its BOM (72 non-ASCII bytes). Verified: the interleave test (per-binary order `ABABABAB`, whole-run control `AAAABBBB`) and the mutex ACL test pass under pwsh 7.7 and Windows PowerShell 5.1.26100. No behaviour change.

## 0.1.0-alpha.122 - 2026-11-11

- **Fix: paged decode read page 0 for every token once a request spanned more than one page (power-of-two `page_size`, the vLLM default 16 included).** The 2026-05 vendor patch that replaced `cuda::fast_mod_div` in `vendor/flashinfer/include/flashinfer/fastdiv.cuh` used a 33-bit magic constant truncated to 32 bits: every power-of-two divisor got quotient 0 and 4999 of the divisors 1..5000 disagreed with true division. Replaced with the Granlund-Montgomery round-up method; it agrees with true division in 20,585,084 host checks (d to 2^32 - 1). The existing smoke test used `page_size` 1 and one token, so it never saw it. Also affects `BatchPagedPrefillPlan` and the other plans that include `fastdiv.cuh` (not separately re-tested).
- **Test: `crates/baracuda-flashinfer/tests/paged_decode_vs_reference.rs`** compares `BatchPagedDecodePlan` with an f64 contiguous-SDPA reference built from the same pages: f16 and bf16, `head_dim` 64/128/256, MHA and GQA group 4, `page_size` 16, shuffled physical pages, garbage in unreferenced pages, `last_page_len` 1 / mid / 16 / 0. Measured on an NVIDIA GeForce RTX 4070 Laptop GPU (local `cargo gpu-test`, not CI): max abs `o` error f16 2.2e-4, bf16 1.7e-3; max abs `lse` error (base 2) 7.8e-7. Fuel's GAP-380 fixtures (16 heads x d64, kv 256): relative error 4.8e-4 (f16) and 3.9e-3 (bf16); 0.034-0.055 ms per eager launch, 0.006-0.018 ms per launch when 8 are captured in a CUDA graph. **CUDA-graph capture works** (`Stream::capture` + `GraphExec::launch`, replay bit-identical to eager).
- **Build: `baracuda-kernels-sys/build.rs` now watches `vendor/`.** Before, editing a vendored header neither reran the script nor invalidated the object cache, so the `fastdiv.cuh` fix did not rebuild anything (the first rerun reproduced the old errors to the digit).
- **Provenance: `vendor/flashinfer/VENDOR.md`.** Checked against `flashinfer-ai/flashinfer` `eee0d75f` (fetched by SHA): `LICENSE`, `NOTICE` and 20 headers byte-identical; the other 7 differ only by the documented patches; `LICENSE-FP16` is byte-identical to `Maratyszcza/FP16` `LICENSE`. Patch #5 text corrected.

## 0.1.0-alpha.121 - 2026-11-11

- **Docs: ROADMAP rows and evidence for a comprehensive CUDA parser (PM [TASK] 2026-11-11; CireSnave 2026-11-11: *"If the CUDA parser is not comprehensive, Baracuda still has work to do to make it comprehensively cover everything CUDA can do."*).** New ROADMAP section with eleven rows, one per construct family in dependency order (shared memory and barriers, warp shuffles/votes, atomics and fences, `cp.async`, inline PTX, cooperative groups, templates/`constexpr`/struct params, launch bounds and attributes, texture/surface, `mma`/`wmma`, the body lift), each with an owner, a size and the existing test that will show it, and `docs/planning/cuda-parser-coverage.md` with the measurements: `baracuda-cuda-parse` refuses ten words and lifts idioms only; Unpopped's IR already has barriers, atomics (integer only), collectives and `mma` but no pointer values, async-copy, texture space, expression-valued grid or struct params (gaps G1-G6, G3-G6 found by reading `kernel.rs`/`exec.rs`, to be confirmed with Unpopped); the vendored FlashInfer `decode.cuh` needs P1, P4-P8 and P11. Scheduled, not started: the 2026-10-28 hold on new parser/emitter features stands. No code change.

## 0.1.0-alpha.120 - 2026-11-11

- **`xtask test-gpu` holds `Global\gpu-run` for one test binary at a time (PM 2026-11-12).** It used to hold the lock across the whole `cargo test`, so a 7-12 h device-tests job starved every other lane's short GPU run (Fuel waited from ~01:43Z). Phase 1 still compiles unlocked (`cargo test --no-run --message-format=json-render-diagnostics`); phase 2 runs `scripts/gpu-run.ps1 -Project baracuda -- <test exe> --include-ignored ...` once per executable named by the JSON artifact lines, from the package directory with `CARGO_MANIFEST_DIR` set, stopping at the first failing binary unless `--no-fail-fast`. `GPU_RUN_TIMEOUT_MIN` defaults to 180 for these calls (a waiter used to abort after 45 minutes). Doc tests are no longer run by `test-gpu` (`cargo test --doc` errors on a package without a library); none is gated on a device, which is not enforced. Off Windows nothing changes.
- **`scripts/gpu-run-mutex.ps1`: a second opener no longer gets "access denied".** `New-GpuRunMutex` created the mutex with a security descriptor, which asks for `MUTEX_ALL_ACCESS` even when it already exists; the ACL grants only `Synchronize|Modify`, so every second `gpu-run` failed with "cannot open ... (access denied)" instead of waiting. Reproduced on a test mutex under pwsh 7.7 before the fix. It now opens an existing mutex with `Synchronize|Modify` first, creates only when absent and retries on a create race. Fuel's and Vulkane's copies carry the same code.
- **`scripts/gpu-run.ps1`: no more false "RECLAIMED stale GPU lock from DEAD pid" on a contended acquire.** The lockfile was read before the wait, and a holder that finished cleanly is dead by the time the waiter looks; it is now re-read after the mutex is owned.
- **Tests.** `scripts/test-gpu-run-interleave.ps1` (CI, Windows, both PowerShell editions) runs two lanes against a unique test mutex with a private lockfile: per-binary holds order `ABABABAB` (pwsh 7.7) and `BABABABA` (powershell 5.1) and never overlap; a whole-run control orders `AAAABBBB`, so the test can see starvation. xtask unit tests `one_lock_hold_per_binary_in_order`, `stops_at_first_failure_unless_no_fail_fast` and `parses_test_executables_and_unescapes_windows_paths` (7 pass; the parser fixture matches real cargo output). `test-gpu-run-mutex-acl.ps1` still passes under both editions. Not run end to end: a real `cargo gpu-test` on the GPU (the lock is held by CI run 43080166028).

## 0.1.0-alpha.119 - 2026-11-12

- **Process: PRs stop editing version lines (CireSnave 2026-11-12, via the PM).** Adopted the fragment-and-stamp kit: `tools/stamp-version.py`, `tools/check-fragment.py`, `.github/workflows/changelog-fragment.yml` (checkout pinned to the SHA the other workflows use), `changelog.d/README.md` and `tools/stamp-extra.txt`. From here a PR carries one `changelog.d/<topic>.md` fragment and no version edit; the PM stamps the number at merge. This PR bumps its own version once (`scripts/bump-version.py 118 119`). Local changes to the kit copy, reported to the PM: `write()` encodes before opening the file and uses `surrogateescape` (the kit crashed with `UnicodeEncodeError` on our cp1252 `CHANGELOG.md` and truncated it); other tracked `Cargo.lock` files (`tools/kiss-ref-diff/Cargo.lock`) are stamped; `tools/stamp-extra.txt` accepts `path ~ REGEX` for the three present-tense version statements (`ARCHITECTURE.md`, `OP-MATRIX.md`, `README.md`). Verified on a scratch copy: a real stamp `0.1.0-alpha.118 -> 0.1.0-alpha.119` changed 80 tracked files, left no `0.1.0-alpha.118` outside `CHANGELOG.md` and `docs/`, `cargo metadata --locked` passed on the root and `tools/kiss-ref-diff`, and `baracuda-cuda-emit` (0.43.1) and `baracuda-cuda-parse` (0.43.0), which track Unpopped's version, were untouched. No code change.

## 0.1.0-alpha.118 - 2026-11-11

- **Docs: R6 review of the `baracuda-kernels` `indexing` family (`docs/planning/api-freeze/r6/indexing.md`).** 196 of 196 items stable. Findings, none fixed here: the `indexing/mod.rs` module doc says the index dtype is `i32` only while nine of eleven plans are generic over `i32`/`i64`, and its dtype list is off (`index_add`/`scatter` also take `f16`/`bf16`; `scatter_add` and `index_select_backward` are `f32`/`f64`); axis and extent fields are `i32` in seven descriptors (`u8` in `scan`/`softmax`/`reduce`); every `sku()` reports `aux_element: I32` even for an `i64` index; `MaskedFillDescriptor` carries both `T` and an `element` field. Version proposed by the lane (PM allocates at gate time). No code change.

## 0.1.0-alpha.117 - 2026-11-11

- **Docs: R6 review of the `baracuda-kernels` `random` family (`docs/planning/api-freeze/r6/random.md`).** 146 of 146 items stable. Findings, none fixed here: three of seven plans (`DropoutPlan`, `DropoutBackwardPlan`, `RandomPlan`) have no `can_implement` and a per-dtype `run`; the `random/mod.rs` doc lists only three of the seven plans and cites a local path; three sampling plans' `run` depends on the `flashinfer` feature. Version proposed by the lane (PM allocates at gate time).

## 0.1.0-alpha.116 - 2026-11-11

- **Docs: R6 review of the `baracuda-kernels` `fft` family (`docs/planning/api-freeze/r6/fft.md`).** 139 of 139 items stable. Findings, none fixed here: only `FftShiftNdPlan` has `can_implement` (the other seven plans validate inside `run`); `run` is per-dtype rather than generic; the ND plans take flat `DeviceSlice` args while the 1-D plans take shaped tensors; the `!Send` thread-safety doc looks wrong (`Cell<c_int>` is `Send`). Version proposed by the lane (PM allocates at gate time).

## 0.1.0-alpha.115 - 2026-11-11

- **Docs: R6 review of the `baracuda-kernels` crate root (`docs/planning/api-freeze/r6/lib.md`).** 71 of 71 items stable. Findings, none fixed here: the root's `Error`/`Result` and about 67 vocabulary names are re-exported from `baracuda-cutlass` and `baracuda-kernels-types`, so those two crates must be frozen in the same pass; 16 rows are feature-gated; three facade modules rename `Error`/`Result` on re-export. Version proposed by the lane (PM allocates at gate time).

## 0.1.0-alpha.114 - 2026-11-11

- **Docs: R6 review of the `baracuda-kernels` `reduce` family (`docs/planning/api-freeze/r6/reduce.md`).** 126 of 126 items stable. One doc finding, not fixed here: the `reduce/mod.rs` doc says `ArgReducePlan` returns `i64` indices while the plan is generic over `i64`/`u32`. Version proposed by the lane (PM allocates at gate time).

## 0.1.0-alpha.113 - 2026-11-11

- **Docs: R6 review of the `baracuda-kernels` `embedding` family (`docs/planning/api-freeze/r6/embedding.md`).** 125 of 125 items stable. Findings, none fixed here: the `embedding/mod.rs` module doc says the index dtype is `i32` only while five of six plans are generic over `i32`/`i64`; sizes are `i32`. Version proposed by the lane (PM allocates at gate time).

## 0.1.0-alpha.112 - 2026-11-11

- **Docs: R6 review of the `baracuda-kernels` `softmax` family (`docs/planning/api-freeze/r6/softmax.md`).** 106 of 106 items stable. Findings, none fixed here: the `softmax/mod.rs` module doc still says sparsemax row extent is limited to 64 (it is 1024, `SPARSEMAX_MAX_EXTENT`); `GumbelSoftmaxPlan` is `!Sync` (a `Cell` cuRAND generator), which freezing the type freezes; `SoftmaxKind` belongs to `unpopped_vocab`. No code change.

## 0.1.0-alpha.111 - 2026-11-10

- **Docs: R6 review of the `baracuda-kernels` `causal_conv1d` family (`docs/planning/api-freeze/r6/causal_conv1d.md`).** 40 of 40 items stable (behind the `mamba` feature). One finding: `CausalConv1dBackwardPlan` has no `can_implement` and its `run` checks no argument (the forward plan and the other backward plans compared do); `instance_norm_backward` has the same gap. Not fixed here. No code change.

## 0.1.0-alpha.110 - 2026-11-10

- **CI: `scripts/publish.ps1` is deleted.** ReleaseAnt R5 (adopted for baracuda) publishes; `scripts/preflight.ps1` (alpha.107) keeps the two baracuda checks. Comments in `ci.yml` and `check-crate-licences.py` that named the old script now name `preflight.ps1` / `releaseant publish`. The release tag's stream comes from the tool's `--tag-version`. No library code changes.

## 0.1.0-alpha.109 - 2026-11-10

- **Docs: R6 review of the `baracuda-kernels` `scan` family (`docs/planning/api-freeze/r6/scan.md`).** 38 of 38 items stable; none proposed for `doc(hidden)` or removal. One cross-family finding for the `indexing` review: axis fields are `u8` in `scan`/`softmax`/`reduce` and `i32` in six `indexing` files. No code change.

## 0.1.0-alpha.108 - 2026-11-10

- **Docs: API-freeze census re-run at `316bb006` (`docs/planning/api-freeze/README.md` section 7.4).** 20 172 `pub` items; `stable` 9 905 to 9 995 (the R6 review denominator), `candidate-for-removal` 8 to 0, and two new `narrow-visibility-candidate` rows (`baracuda-kernels` `linalg/handle_init.rs`: `create_cublas_handle`, `create_cusolver_dn_handle`). The committed TSVs are not rewritten. No code change.

## 0.1.0-alpha.107 - 2026-11-10

- **CI: `scripts/preflight.ps1` (ReleaseAnt R5 adoption).** The two baracuda-specific publish checks (every publishable crate's licence files identical to the root copies; `baracuda-cuda-emit` / `baracuda-cuda-parse` MAJOR.MINOR equal to their `unpopped` requirement) now run as a standalone script before `releaseant publish`. It uploads nothing. `scripts/publish.ps1` is deleted in a follow-up. No library code changes.

## 0.1.0-alpha.106 - 2026-11-08

- **Breaking: `baracuda-seam` replaces its own copy of the handshake with `fireline-announce` `~0.1`.** FireLine published `fireline-announce` 0.1.0 on 2026-11-08, merging Fuel's `fuel-kernel-seam-announce` and this crate's former copy. `baracuda-seam` now keeps only what is Baracuda's (`BARACUDA_PROFILE`, `BARACUDA_CAPABILITIES`, `baracuda_hello()` and the C entry point `baracuda_seam_hello`) and re-exports `fireline-announce`'s envelope, so `baracuda_seam::SeamHello`, `SEAM_MAGIC` and the `SEAM_CAP_DLPACK_EXT_*` names still resolve (now fireline's types). Changed API: `SeamHello::parse_hello` is `SeamHello::from_wire_bytes`; `SeamHello::negotiate(&other) -> Option<u16>` is `negotiate_with_role(local, remote, Role) -> Result<Negotiated, SeamError>` (role-aware: the provider-only capability bits come from the provider); `SeamError` has different, `#[non_exhaustive]` variants (it also rejects a non-ascending profile list); `SEAM_CAP_JIT_ON_REQUEST` is `SEAM_CAP_PROVISION_ON_REQUEST` (same bit 32). Removed: `SEAM_CAP_KISC_FRAMING` (bit 34) and `SEAM_CAP_RECIPE_IMPORT` (bit 35), which were provisional, unallocated by `fireline-announce` and never advertised, so nothing negotiates on them. **The wire did not change:** the same 56 bytes and the same advertised capability word (bits 0-5 and 32, `0x0000_0001_0000_003F`); `tests::advertised_wire_bytes_are_pinned` holds the literal bytes and passed against the old copy before the replacement. Also new: a test that every advertised bit is allocated (`unallocated_capabilities() == 0`), and a test that a consumer built on `fireline-announce` negotiates with `baracuda_hello()` as it arrives over the wire. Verified: 8 tests pass, `clippy -D warnings` clean, a mutation advertising bit 34 fails 3 of them, rustfmt `--check` over the tree passes. Not verified: against a real Fuel build, and no hardware run (none involved).

## 0.1.0-alpha.105 - 2026-11-08

- **Breaking: `baracuda-cuda-seam` moves from `fuel-kernel-seam{,-types}` `^0.43` to FireLine's `fireline-synth` and `fireline-grammar` `~0.1`.** FireLine published both on 2026-11-08 (0.1.0, tag v0.1.0); their grammar and synth API is item-for-item the one Fuel published as `fuel-kernel-seam-types` and `fuel-kernel-seam`, and Fuel is swapping its own crates for them. `BaracudaSynthesizer` now implements `fireline_synth::Synthesizer` (not `fuel_kernel_seam::Synthesizer`), and the region types it converts from are `fireline_grammar`'s, so a consumer must build against the same FireLine versions; with the old crates it no longer type-checks. The requirement is `~0.1`, never `^` (FireLine's rule: each crate's version follows its interface). `tests/seam_pin.rs` now demands the tilde and that the old Fuel crates are absent (a `^0.1` pin fails it). Verified: `clippy -D warnings` clean for the default and the `nvrtc,device-tests` feature sets, 17 library and 4 `seam_pin` tests pass, the graph holds one copy each of `fireline-grammar`, `fireline-synth` and `unpopped-vocab` 0.43.2. Not verified: no hardware or device-tests run, no compile against Fuel's `jit-synth` swap, MSRV 1.88 not run for this crate (it declares none). Not changed: `baracuda-seam` (its own `SeamHello` duplicate) and `fireline-announce`, which is a separate Breaking change.

## 0.1.0-alpha.104 - 2026-11-08

- **Docs: clock-sampled release re-run of the Conv2d picker measurement (SA-49).** `docs/conv2d-picker-measurements.md` gains a section from two release runs on 2026-11-08 with the SM clock sampled at 1 Hz out of process: the clock read 2550 MHz in 87 of 127 and 91 of 126 busy rows (the driver maximum is 3105 MHz), f32 wins shrink to 1.2x to 1.9x on the 3x3 shapes (pinned time 0.26 to 0.28 ms, about half the unsampled release run), f16 and bf16 still lose on the 1x1 and dilated shapes, and 34 of 39 rows agree between runs within 25%. The picker stays opt-in. Not controlled: other lanes' nvcc builds ran during both runs (host CPU mean 29% and 34%), one device and driver, and the exe is the 2026-11-06 build. No code change.

## 0.1.0-alpha.103 - 2026-11-08

- **Fix: `scripts/gpu-run.ps1` creates `Global\gpu-run` open to every authenticated account (gpu-run v4).** The mutex was created with the default ACL (SYSTEM, Administrators and the creating account only), so the runner accounts (ghr-baracuda, ghr-fuel, interactive lanes) locked each other out of the machine-wide GPU lock: device-tests run 42386434774 spent 2h35m building `baracuda-kernels`, then `gpu-run.ps1:119` failed with `Access to the path 'Global\gpu-run' is denied` and the step ran 0 tests. The new `scripts/gpu-run-mutex.ps1` (`New-GpuRunMutex`, dot-sourced) grants Authenticated Users Synchronize|Modify, under both pwsh 7 (`MutexAcl.Create`) and Windows PowerShell 5.1; the mutex name is unchanged. `scripts/test-gpu-run-mutex-acl.ps1` runs the real script under a unique test mutex name and reads the ACL back (red before: SYSTEM, Administrators, creator only; green after, both editions) and runs in CI on Windows. Verified: the ACL read-back on both editions. Not verified: a second real account opening the mutex, and the first creator wins, so every copy of `gpu-run` (Fuel, Vulkane) must carry this change before the next shared run; a mutex still alive from an older `gpu-run` keeps its old ACL until its holder exits.

## 0.1.0-alpha.102 - 2026-11-07

- **CI: a failed device-tests step no longer skips the steps after it.** Each of the 34 `cargo gpu-test` steps in `device-tests.yml` now has `if: ${{ !cancelled() }}`. Run 42366907753 failed one kernels test and skipped the 33 later steps, so cutlass and the rest never reported. The job still concludes failure if any step fails, so the Device tests detector stays red until a full pass exists. A job timeout counts as cancelled, so later steps do not run then; the 720-minute limit is unchanged. Workflow only; no code or test change. Not verified: the workflow has not run with this change yet.

## 0.1.0-alpha.101 - 2026-11-07

- **Diagnostics: the flash-SDPA launchers name which CUDA call failed.** The bespoke flash kernels returned `1000 + cudaError_t` both when the serialized `cudaFuncSetAttribute` failed and when `cudaGetLastError()` after the `<<<>>>` launch reported an error, so the intermittent `KernelInternal(1001)` (`cudaErrorMissingConfiguration`; CI runs 42260016489 and 42366907753, hdim96 fp16 `fa2_fanout_hdim96_f16_causal`) could not say which. The six post-launch checks (four in `baracuda_flash_sdpa.cuh`, two in `baracuda_flash_sdpa_sm89.cuh`) now return `2000 + cudaError_t` through `launch_failure_code`; the attribute-call sites keep `1000 + n`. So the next red reads `1001` = the attribute call or `2001` = the launch check. No behaviour change on success. Verified: the three translation units that include the headers (`flash_sdpa_fp.cu`, `flash_sdpa_sm89.cu`, `flash_sdpa_backward_fp.cu`) compile with nvcc for sm_89. Not verified: no test forces either failure, and the 1001 was not reproduced locally. A mutex across set + launch is deliberately not added until the evidence says the set.

## 0.1.0-alpha.100 - 2026-11-07

- **CI: the device-tests job limit goes from 360 to 720 minutes.** Two runs on 2026-11-07 (42303647250, 42318553376) each reached the 360-minute limit (6h00m42s and 6h00m44s) before the job finished, one inside `baracuda-flashinfer` and one inside `marlin + awq`, so no run has completed since the repository moved and the device-tests detector had no successful run to find. Workflow limit only; no code or test change. Splitting the heavy steps into separate jobs is separate, later work.

## 0.1.0-alpha.99 - 2026-11-07

- **Docs: `baracuda-cuda-seam`'s crate doc no longer says "Not published".** It is on crates.io (9 versions, newest alpha.95) and depends on `fuel-kernel-seam{,-types}` by registry version; the doc described the earlier git-rev dependency. Doc comment only, no code change.

## 0.1.0-alpha.98 - 2026-11-06

- **Docs: the upstream mHC.cu backward report is replaced and now points at the filed issue.** AndreSlavescu/mHC.cu#11 was opened (2026-11-06) for two backward defects at upstream a426939c. `docs/mhc-upstream-backward-defects.md` and `docs/repro/` (from #303) are rewritten: the repro is now a pass/fail finite-difference test (four checks, fails on unmodified upstream, passes with the included patch), the derivation is folded in, and the dL/dx defect is stated correctly: the C++ `MHCLayer::backward` leaves the two path gradients in `d_x_expanded` and `d_x_mixed` unsummed (the Python binding sums them); it is not a missing sum over a dimension. Measured on RTX 4070 Laptop only; the batched n=4 backward, the dynamic-H path and the Python binding were not run. `vendor/mhc/VENDOR.md` records the report. No code change.

## 0.1.0-alpha.97 - 2026-11-06

- **Diagnostics: a failed CUTLASS `cudaFuncSetAttribute` now names its CUDA error.** CUTLASS maps every CUDA runtime failure in `initialize` / `run` to
  `Status::kErrorInternal`, which the 22 wrappers returned as the bare status `5`. They now return `1000 + cudaError_t` (the encoding the flash-SDPA launchers already
  use) when the runtime still has an error pending, and `5` when it has none. Surfaces as `Error::KernelInternal(1000 + n)`. Read from CUTLASS 4.2.0 `gemm.h` `run()`:
  a failed `cudaFuncSetAttribute` returns with its error still pending, so it is named; a failed launch is read by CUTLASS's own `cudaGetLastError()` first, which clears
  it, so a launch failure still reports `5`. A destroyed-stream launch confirmed that: it returned `5` with this change. So the next red tells the two apart: `1000 + n`
  is the attribute call, `5` is the launch or CUTLASS itself. Motivation: device-tests run 42223264937 on 094932d1 failed `tf32_gemm_rcr_sm80_64_64_32` with
  `KernelInternal(5)`; 340 local runs (RTX 4070 Laptop, `gemm_alpha9_smoke`, fresh processes, up to 4 loops at once) did not reproduce it, so the cause is not established
  and no mutex is added. No test forces an attribute failure, so the `1000 + n` path itself is unexercised. A caller that matched `KernelInternal(5)` on these paths can now
  see `KernelInternal(1000 + n)`.

## 0.1.0-alpha.96 - 2026-11-06

- **Docs: Conv2d picker re-measured in the release profile** (ROADMAP SA-49 item 5; `docs/conv2d-picker-measurements.md`, last section). Two back-to-back
  release-profile runs of `tests/conv2d_picker_measure.rs` on `main` 094932d1 (RTX 4070 Laptop, sm_89): 29 of 39 rows reproduce within 25%; f16 / bf16 still lose on
  most shapes; the f32 3x3 and dilated wins hold; three f32 1x1 rows flip between runs. Pinned times differ from the debug-profile tables for a reason not established,
  so the warm-up result is neither confirmed nor shown to be an artefact. The picker stays opt-in. No library code change.

## 0.1.0-alpha.95 - 2026-11-06

- **Fix: concurrent plan creation failed with `KernelInternal(-1)`.** `cublasCreate_v2` and `cusolverDnCreate` return
  `NOT_INITIALIZED` when threads create handles at once (cold-start library init; cuSOLVER initialises cuBLAS internally, so
  the two race each other). Measured on `main` at 15075cd1: 6 of 40 runs of `linalg_ormqr_batched_smoke` at 32 threads failed,
  every failure printing `cublasCreate_v2 status=1`. All handle creation (14 plan sites in `baracuda-kernels`, the
  `fused_linear_cross_entropy` plan, and the `cusolver_facade` / `gemm_dense_cublas_facade` C entry points Fuel calls) now
  goes through one process-wide lock, `baracuda_kernels_sys::handle_init`. The two retry loops that masked the race
  (`fused_linear_cross_entropy`, `gemm_dense_cublas_facade`) are removed. No API change. New test
  `linalg_handle_init_concurrency` (32 racing threads in each of 40 fresh processes; 7 of 40 failed with the lock disabled,
  0 of 40 with it), and `linalg_ormqr_batched_smoke` creates its reference handles through the same helper.

## 0.1.0-alpha.94 - 2026-11-05

- **`baracuda-cuda-emit`: `extern_asm_cuda`** (ROADMAP U11 step 3; design `docs/u11-ptx-leg-design.md`). New default-off
  feature `extern_asm_cuda`: `extern_asm_cuda(decl, args, results)` spells the `cuda-ptx` inline-asm body of an Unpopped
  `ExternDecl` as one CUDA `asm` statement, renumbering operands (Unpopped: params then results; CUDA: outputs first) and
  refusing with a typed `ExternError` (no body, symbol body, memory/sync effects, bad constraints/operands/template). It
  never uses the `reference`. No existing emitted output or Fuel-facing surface changes.
- Evidence: 6 unit tests (clippy `-D warnings` clean); `tests/extern_ptx.rs` ran on an RTX 4070 Laptop (sm_89) under
  `gpu-run.ps1`, 2 passed: `fma.rn.f32` (6096 elements) and `popc.b32` (1009) bit-exact against the oracle running the
  reference kernels (NaNs compared as one value). Mutants caught on the device: `fma.rz`, popc reference off by a bit,
  swapped template, swapped operand numbering. The runner command and CI now enable the feature.
- **`baracuda-cuda-seam`**: pins `fuel-kernel-seam` and `fuel-kernel-seam-types` to `^0.43` (was `0.42.0`) so Fuel's
  0.43.0 resolves against it (Fuel adopts unpopped-vocab 0.43.2). The lockfile moves both to 0.43.0.
- **`baracuda-cuda-emit` 0.43.1** (PM-allocated; `baracuda-cuda-parse` stays 0.43.0, unchanged). alpha.94's `extern_asm_cuda` (a new
  public module, +425 lines) changed the crate after 0.43.0 was published from alpha.93, and crates.io cannot take a changed
  0.43.0. The number follows the Unpopped 0.43 line (versioning exception above), so this is a patch bump: 0.43.1 is the
  first release that carries `extern_asm_cuda`. The workspace pin and the lockfiles move to 0.43.1; nothing else changes.

## 0.1.0-alpha.93 - 2026-11-05

### Changed (**breaking** for `baracuda-cuda-emit` / `baracuda-cuda-parse`: they move to 0.43.0 with `unpopped` 0.43)
- The `unpopped` family moves 0.40.0 -> 0.43.2 (`unpopped`, `unpopped-vocab`, `unpopped-cpu-c`), `baracuda-cuda-emit` and `baracuda-cuda-parse` 0.40.0 -> 0.43.0 (MAJOR.MINOR follow Unpopped), `fuel-kernel-seam` and `fuel-kernel-seam-types` 0.35.2 -> 0.42.0 (the first Fuel seam on `unpopped-vocab ^0.43.2`), and the `vulkane-slang-emit` / `-parse` dev-dependencies 0.20.2 -> 0.21.0. The graph holds one copy of `unpopped-vocab` (`cargo tree -d --workspace -e normal,dev,build`: no duplicates). `baracuda-cuda-seam` needed no source change against Fuel's 0.42.0.
- **Behavioural change (panic -> error):** a `RowReduce` plan with a `Prod` stage used to panic (`unpopped` 0.40's plan gate panicked; with 0.43.2 the gate admits it and the emitter's own backstop `panic!` would have fired). `baracuda-cuda-emit` now returns a typed `LowerError::UnsupportedOp` naming the stage. No emitted output changes for valid inputs.
- **Declined, not supported:** `unpopped` 0.43 made `ReduceOp` `#[non_exhaustive]` and added seven variants, `And`, `Or`, `Xor`, `MaxNum`, `MinNum`, `ArgMax` and `ArgMin`. The CUDA backend has no spelling for any of them; a plan that carries one is declined with a typed `LowerError::UnsupportedOp` ("no CUDA spelling for ReduceOp::...") from each of the 13 `ReduceOp` matches in `src/cuda.rs` (reduction, row-reduce, scan, window), never a panic. A new test covers each of the seven at the dtypes the plan gate admits. `scan_identity` and `emit_block_scanners` (private) now return `Result` to carry the decline; a new `sum_identity` holds the additive identity literal.
- Test expectation updated for `unpopped` 0.43.2's wording of the integer-`Mean` refusal ("an integer Mean reduction has no defined semantics").
- Evidence (debug build, `DOCS_RS=1`): `baracuda-cuda-emit` lib 333 passed; `backend_declines` 3, `fuzz` 5, `contract` 50, `jit` 22, `kernelgen_cli` 3, `lift` 2, `link` 2, `new_node_declines` 1; `baracuda-cuda-parse` `convert` 14; `baracuda-cuda-seam` lib 17 and `seam_pin` 3. The feature-gated device targets were not run.

## 0.1.0-alpha.92 - 2026-11-05

Docs only. No code, no device run.

### Docs
- `docs/u11-ptx-leg-design.md`: design note for the PTX leg of Unpopped's typed `Extern` (ROADMAP U11 step 3): spell one `cuda-ptx` asm body (`extern_asm_cuda`, a new default-off feature of `baracuda-cuda-emit`) and compare `fma.rn.f32` and `popc.b32` with their reference kernels on the device, exact. Records that Unpopped 0.43.2 (published 2026-11-05) has `ExternDecl` and that `baracuda-cuda-emit` has no kernel-layer emitter; the build is blocked on the unpopped 0.43 family move, which waits on Fuel's seam crates and Vulkane's dev-dependencies. PM rulings of 2026-11-05 (the seam hold does not cover the narrow feature) are in the note. Nothing built.

## 0.1.0-alpha.91 - 2026-11-04

### Tests / Docs
- `baracuda-kernels`: `tests/conv2d_picker_measure.rs` now runs a 500 ms untimed busy warm-up before each timed loop and repeats each (shape, dtype, mode) 3 times. The test's host side (debug-build data fill, upload, download) left the GPU idle long enough to drop to P8 (210 to 390 MHz in a sampled run), and the 20-run timed loop (about 12 ms) finished before the clocks ramped, so every timing in the alpha.90 / #323 tables was taken at a low and varying clock. baracuda#324's half-precision slowdown (f16 3x3 64ch pinned 3.8 ms vs alpha.64's 0.59 ms) was this, not a device change: the 5 alpha.64 shapes alone reproduced alpha.64 (0.599 ms), and with the warm-up the same row reads 0.371 ms.
- **Reversed: the picker claims of alpha.90 (#323).** With the clock held (P0, 2550 MHz for 22 of 37 samples, other samples P0 1170 to 2565 MHz and P3 to P5), the picker wins f32 on 9 of 13 shapes (3x3 1.18x to 1.85x, dilated 3x3 1.3x to 1.4x) and loses 4 (1x1 256->64 0.18x, 64->256 0.80x, 512->128 0.57x, 1024->256 0.65x): three of the four 1x1 shapes alpha.90 called 1.5x to 2.0x wins lose, and dilated 3x3 wins 1.3x to 1.4x, not 2.1x to 2.3x. Half precision is at or above 1.0x on 1 of 13 shapes in each of f16 and bf16 (most 0.3x to 0.99x; dilated bf16 0.21x and 0.33x), which is what alpha.64 found, not the "mostly at or above 1.0x" of alpha.90. Absolute times are lower than alpha.62 / alpha.64 for the same shapes (f32 3x3 64ch pinned 0.263 ms vs 0.40 ms), so those entries' absolute numbers were also low-clock. The picker stays opt-in and nothing supports a default flip. One device, one run of 3 samples; min / median differ by up to 1.6x on some rows. Command, conditions and tables: `docs/conv2d-picker-measurements.md`. ROADMAP SA-49 (1), (4), (5) updated. No library code change.

## 0.1.0-alpha.90 - 2026-11-04

### Tests / Docs
- `baracuda-kernels`: `tests/conv2d_picker_measure.rs` now covers 13 shapes (adds four 1x1 shapes, grouped, depthwise and dilation 2 / 4) and repeats each 3 times (alpha.91; 5 here), printing min / median (ROADMAP SA-49 items 4 and 5). The timings this entry first reported were taken with the GPU at a low clock and are replaced by alpha.91's: see `docs/conv2d-picker-measurements.md`. No library code change.

## 0.1.0-alpha.89 - 2026-11-04

### Docs
- Docs only: internal review records updated for the cuDNN forward-algorithm picker and the mHC Sinkhorn adjoint wrapper.

## 0.1.0-alpha.88 - 2026-11-03

### Fixed

- **Double rounding in f64 -> f16/bf16 and wide-integer -> bf16 casts (correctness; NOT the `half` crate bug).** Four device sites converted through `float`: `cast_value<double, __half / __nv_bfloat16>` and `cast_value<int32_t / int64_t / uint32_t, __nv_bfloat16>` (`baracuda_cast.cuh`, used by `CastPlan`), `store_from_f64<__half / __nv_bfloat16>` (`baracuda_dtype_promote.cuh`) and the emitter's generated `store_from_f64_{f16,bf16}` (`baracuda-cuda-emit`, `cuda.rs`). Rounding the source to `float` and then to half/bf16 rounds twice: when the first rounding lands exactly on a half/bf16 tie, ties-to-even can choose the wrong neighbour (`1 + 2^-11 + 2^-40` -> `1.0` instead of `1.0009765625`; `2^30 + 2^22 + 1` -> `2^30` instead of `2^30 + 2^23` in bf16). The error is one unit in the last place of the target type, only on inputs within about 2^-24 (relative) of a tie. They now use the direct single-rounding intrinsics `__double2half`, `__double2bfloat16`, `__int2bfloat16_rn`, `__ll2bfloat16_rn`, `__uint2bfloat16_rn`. Two code comments that called the float hop "lossless" were wrong and are corrected. Integer -> half and int8/int16/uint8 -> bf16 are unchanged: they are exact in `float` for every value that is finite in the target.
- **Separate from the `half` crate defect.** `half` 2.7.1 `f16::from_f64` also mis-rounds some near-ties (reported by unpopped: `from_f64(0.04518128032270489)` gives `0.045166015625`, the nearest f16 is `0.045196533203125`). baracuda library code does not call `from_f64`; only test inputs do (8 test files), and the new test's reference is an independent integer implementation. The two bugs have different causes and different fixes.
- **New test** `crates/baracuda-kernels/tests/cast_exact_rounding_smoke.rs` (device-gated): about 4.7k f64 -> f16 and 4.7k f64 -> bf16 inputs (near-tie on both sides, exact ties, the documented counterexample, random values) and i32 and i64 -> bf16 cases, each compared bit-for-bit with an exact round-to-nearest-even reference. Device-verified on an RTX 4070 Laptop (sm_89), main 069084c2 plus this diff, built with `cargo test --locked -p baracuda-kernels --features mhc,device-tests --test cast_exact_rounding_smoke --no-run` and run under `scripts/gpu-run.ps1`: with the fix 4 ran, 4 passed (4750 f16 and 4749 bf16 values, 0 mismatches); with the four device sites reverted to the old code, 3 of 4 FAILED (61 of 4750 f16 and 61 of 4749 bf16 casts wrong, plus the integer cases) and the host-only reference self-check passed. Not tested on device: `u32 -> bf16` (`CastPlan<u32, _>` does not exist; the one-line fix is covered by the same pattern) and the emitter's generated `store_from_f64_*` (host unit test of the generated text only).
- **Affected published versions** (checked with `git grep` over the release tags and the crates.io sparse index, 2026-11-03; the other published versions were not individually unpacked): the `baracuda_cast.cuh` casts are present at every tag from `v0.0.1-alpha.23` through `v0.0.1-alpha.81`, at `v0.1.0-alpha.16`, `v0.1.0-alpha.25` and `v0.1.0-alpha.80`; the hand-written `store_from_f64` is present from `v0.0.1-alpha.64` through `v0.1.0-alpha.80`; the emitter helper is present at `v0.0.1-alpha.79` onward. On crates.io `baracuda-kernels-sys` has 74 versions (`0.0.1-alpha.26` .. `0.1.0-alpha.80`), of which only `0.1.0-alpha.80` is not yanked; `baracuda-cuda-emit` has 14 versions (`0.0.1-alpha.79` .. `0.40.0`), all live. Unpublished `main` alphas 0.1.0-alpha.28 .. 87 carry it too.
- **Advisory:** no RustSec / GHSA is proposed. The fault is a one-ulp numeric rounding difference on rare near-tie inputs: no memory-safety, soundness, confidentiality, integrity or availability impact, and the result is still a correctly formed half/bf16 value within 1 ulp of the exact answer. RustSec's scope is vulnerabilities, unsoundness and unmaintained crates; a precision regression of this size is a bug fix. The PM can overrule.
- Workspace 0.1.0-alpha.87 -> alpha.88. No ABI change (device-side helper bodies only).

## 0.1.0-alpha.87 - 2026-11-03

### Documentation

- Docs only, no code, no device run: internal review records updated.
- Workspace 0.1.0-alpha.86 -> alpha.87.

## 0.1.0-alpha.86 - 2026-11-03

### Changed

- **SA-31 Tier 3 device evidence (docs only; no code change).** `HyperConnectionPlan<f16>` / `HyperConnectionPlan<bf16>` (alpha.85) are now device-verified on an RTX 4070 (sm_89), run under `scripts/gpu-run.ps1` from `main` at d98a0d0b, built with `cargo test --locked -p baracuda-kernels --features mhc,device-tests --test hyper_connection_half_smoke --test hyper_connection_smoke --no-run` (CARGO_BUILD_JOBS=4; cold CUDA forge 114m15s). `tests/hyper_connection_half_smoke.rs`: 3 ran, 3 passed (f16 and bf16 match the f32 path on the widened inputs; a forward-only plan has no backward). `tests/hyper_connection_smoke.rs` (f32 control: f64 reference and central-difference backward): 5 ran, 5 passed. `cargo test --locked -p baracuda-kernels --features mhc,device-tests --lib hyper_connection` (device-free): 5 ran, 5 passed. This closes the alpha.85 entry's "Not device-run in this entry yet".
- Workspace 0.1.0-alpha.85 -> alpha.86.

## 0.1.0-alpha.85 - 2026-11-02

### Added

- **SA-31 Tier 3: `HyperConnectionPlan<f16>` and `HyperConnectionPlan<bf16>` (activation dtype).** Pure Rust, no new CUDA and no ABI change: for `T = f16 / bf16` the plan widens `x_expanded` into f32 scratch it owns (`CastPlan<T, f32>`), runs the vendored f32 path unchanged, and narrows `out` back (`CastPlan<f32, T>`); a training plan does the same for `d_out` and the five gradients. The result equals the f32 path on the widened inputs rounded once to `T`; the cast is a scratch conversion, not a change to the numerics. The RMSNorm gamma stays bf16 and `h_pre` / `h_post` / `h_res` stay f32. Cost per call on top of the f32 path: `12 * E` bytes of cast traffic forward (`E = batch * n_streams * hidden_dim`; widen reads 2E and writes 4E, narrow reads 4E and writes 2E), the same again for backward, and `8 * E` bytes of plan-owned scratch forward (`HyperConnectionPlan::scratch_bytes` gives the exact figure, training included). Half plans need `E <= i32::MAX` (the cast kernels count in i32) and a run takes a lock on the scratch, so concurrent runs on one plan serialise. **Not device-run in this entry yet**: the device tests are `tests/hyper_connection_half_smoke.rs`; evidence goes in the PR.
- Workspace 0.1.0-alpha.84 -> alpha.85.

## 0.1.0-alpha.84 - 2026-11-02

### Changed

- **SA-17: `histogram_f32_basic` tolerance tightened from +-5 to +-1 (test only).** Inputs are exactly `i/1000` over 10 bins, so each bin holds 100; a bin-boundary shift of up to five cells used to pass. Measured on the RTX 4070 Laptop (sm_89): bin counts `[100, 100, 100, 100, 100, 100, 101, 99, 101, 99]` (f32 rounding of `i/1000` at a bin edge moves one cell). `histogram_smoke` 2 ran, 2 passed under `gpu-run` with `--features device-tests`. The other 157 inline `.abs() < N` bounds in `crates/*/tests` were read: epsilon multiples, divisor-conditioning (`v.abs() < 0.05`) and RNG statistics, all sound.
- Workspace 0.1.0-alpha.83 -> alpha.84. No library code changed.

## 0.1.0-alpha.83 - 2026-11-02

### Documentation

- **Device evidence for the restored float MMVQ (RTX 4070 Laptop, sm_89, main `173d1a71`, 2026-11-02).** `cargo test --locked -p baracuda-kernels --features device-tests`, each test binary run directly under `scripts/gpu-run.ps1`: `gguf_mmvq_smoke` 2/2, `mmvq_f16_bf16_smoke` 6/6, `mmvq_strided_smoke` 10/10, `mmvq_ncols64_decline` 5/5, `mmvq_launcher_width_decline` 2/2; 25 ran, 25 passed, 0 failed, 0 ignored. Without `--features device-tests` these binaries report `ok. 0 passed` (vacuous), so the ran count matters.
- Workspace 0.1.0-alpha.82 -> alpha.83. Docs only; no code change.

## 0.1.0-alpha.82 - 2026-11-02

### Changed

- **Codacy complexity refactor of the restored GGUF MMVQ code; no behaviour change.** `quantize/gguf/mmvq.rs`: `select` split into `check_dmmv_width` (#127) and `check_w_offset_alignment` (debug-only, no-op in release); the six `dispatch_*` functions (9-10 parameters, up to 74 lines) replaced by a `Launch` struct plus six one-line-per-format `pick_*` tables returning FFI function pointers (the 66 variant->symbol pairs are identical to before, checked programmatically). `benches/mmvq.rs`: `bench_mmvq` split into `Cell::build` / `Cell::run_once` / `bench_cell`. Existing tests unchanged. No kernel, FFI or ABI change.
- Workspace 0.1.0-alpha.81 -> alpha.82.

## 0.1.0-alpha.81 - 2026-11-02

### Fixed

- **Version-bump collateral repaired.** The alpha.77->78 and alpha.78->79 bumps used a blind `alpha.OLD -> alpha.NEW` replace and rewrote historical text: Fuel's bisect and pin records (`docs/gap-001-emitter-exoneration.md`, `docs/design/2026-08-06-unpopped-extraction-plan.md`), `alpha.78 all-zero` comments in five emitter/bench test and example files, and two lines of `OP-MATRIX.md`. All restored to their pre-bump text (taken from git, `git show c7a659ae`). Docs/comments only; no code, kernel or ABI change.
- New `scripts/bump-version.py OLD NEW` replaces only exact `version = "0.1.0-alpha.OLD"` lines in tracked `Cargo.toml`/`Cargo.lock` and the three present-tense current-version statements; `scripts/test_bump_version.py` (run in CI) fails on a blind replace.
- Workspace 0.1.0-alpha.80 -> alpha.81.

## 0.1.0-alpha.80 - 2026-11-02

### Added

- **Restores the float-activation GGUF MMVQ removed in alpha.79** (PM ruling 2026-11-01: `mmvq.cu`, `mmvq_batched.cu`, `baracuda_mmvq_batched.cuh` have 0 dp4a / q8_1 hits, and Fuel binds the `bk::mmvq_*` call paths). `baracuda-kernels-sys`: those three files and 204 FFI symbols (`baracuda_kernels_mmvq_*`, `_mmvq_batched_*`); `baracuda-kernels`: `GgufMmvqPlan`, `GgufMmvqBatchedPlan` (+ Args/Descriptor/Format/Activation types), their tests, and the `mmvq` bench without its multi-M section. Additive against alpha.79: `ABI_VERSION` stays 2 (manifest 5426 -> 5630 entries, 0 changed).
- Still removed (alpha.79, not restored): `mmvq_multim`, `quantize_q8_1`, `moe_*` kernels and `vendor/fuel-q8_1`, with `GgufMmvqMultiM*` and the `moe` module.

## 0.1.0-alpha.79 - 2026-11-01

### Removed (BREAKING)

- **Integer-dot / MMVQ / MoE-GGUF kernels (board 307, CireSnave 2026-11-01: "Yank even if it breaks something but then immediately publish versions without those kernels").** `baracuda-kernels-sys`: `kernels/gguf/{mmvq,mmvq_batched,mmvq_multim,quantize_q8_1}.cu`, `kernels/include/baracuda_{mmvq_batched,mmvq_multim,moe}.cuh`, `kernels/moe/*.cu`, `vendor/fuel-q8_1/`, and all 301 FFI symbols (`baracuda_kernels_mmvq_*`, `_mmvq_batched_*`, `_mmvq_multim_*`, `_quantize_q8_1_*`, `_moe_*`). `baracuda-kernels`: `GgufMmvqPlan`, `GgufMmvqBatchedPlan`, `GgufMmvqMultiMPlan` (+ Args/Descriptor/Format/Activation types), the `moe` module (`MoePlan`/`MoeArgs`/`MoeDescriptor`/`MoeVariant`), their tests and the `mmvq` bench. Kept: `GgufDequantizePlan` (dequantize, then multiply with a float GEMM), NF4, and all other paths. No new int8 per-vector dot kernel was added.
- C `ABI_VERSION` 1 -> 2 (`abi/abi-manifest.tsv`: 5727 -> 5426 entries, 0 changed). `QuantizeKind::GgufMmvq` (baracuda-kernels-types) is left in place as an op identifier.
- Workspace 0.1.0-alpha.78 -> alpha.79. All 73 prior `baracuda-kernels-sys` versions are yanked.

## 0.1.0-alpha.78 - 2026-11-01

### Changed

- `unpopped`, `unpopped-vocab`, `unpopped-cpu-c` 0.38.4 -> 0.40.0 (root pins, `baracuda-cuda-emit` dev-dep, `tools/kiss-ref-diff` incl. its lock); `fuel-kernel-seam`/`-types` 0.34.0 -> 0.35.2; `vulkane-slang-emit`/`-parse` 0.19.0 -> 0.20.2. `baracuda-cuda-emit` and `baracuda-cuda-parse` 0.38.4 -> 0.40.0 (MAJOR.MINOR follows unpopped). One copy of each in both graphs (`cargo tree -d`). No source changes.

## 0.1.0-alpha.77 - 2026-10-31

### Fixed

- **KISS-OPS-6.13-0010/-0011 (window geometry):** pool and im2col plans computed the output extent with Rust's truncating `/`, so a negative numerator smaller than the stride gave extent 1 where KISS says 0 (`h_in=3, window=4, stride=4`). New `window_axis::out_extent` uses `floor((n+2p-D)/s)+1` with `D=d(k-1)+1`, 0 if no window fits. `Im2ColPlan` and `Im2Col1dPlan` (and `col2im1d`) now decline any axis where an output window has no in-bounds tap, including KISS's control `n=1,k=2,d=2,s=1,p=1`. Host-only verified (9 lib unit tests, NOT run on device); for valid shapes the extent is unchanged. Not touched: the same truncating formula in conv, conv-transpose and lp_pool.

## 0.1.0-alpha.76 - 2026-10-31

### Changed

- `unpopped`, `unpopped-vocab`, `unpopped-cpu-c` 0.38.1 -> 0.38.4 (root pins, `baracuda-cuda-emit` dev-dep, `tools/kiss-ref-diff` incl. its lock). `baracuda-cuda-emit` and `baracuda-cuda-parse` 0.38.1 -> 0.38.4: both are the crates on the Versioning exception above (their number answers "which `unpopped` does this work with"), and by the practice recorded in their `Cargo.toml` comments and every prior bump (0.34.11, 0.35.3, 0.36.0, 0.38.1) the PATCH is set equal to the Unpopped patch they build against. `fuel-kernel-seam` / `-types` stay at 0.34.0 (their `unpopped-vocab ^0.38.1` accepts 0.38.4); `vulkane-slang-*` stay at 0.19.0. The graph holds one copy of each (checked in both lockfiles). No library source changed; the int Div/Shl/Shr totality rules of unpopped 0.38.3 are NOT implemented in the emitter (held until the Frontend/Backend seam settles, PM 2026-10-31).

## 0.1.0-alpha.75 - 2026-10-31

### Fixed

- **Test only (SA-17):** `roi_align_full_image_f32_smoke` compared against 2x2 quadrant means with tolerance 4.0, which is larger than the 2.0 gap between adjacent cells, so a left/right-swapped output passed. It now pins the exact torchvision-convention values `[6.0, 7.75, 13.0, 14.75]` at 1e-4 (device-verified sm89). No library code changed.

## 0.1.0-alpha.74 - 2026-10-31

### Changed

- **BREAKING (version line):** `unpopped`, `unpopped-vocab`, `unpopped-cpu-c` 0.36.0 -> 0.38.1 (root pins, `baracuda-cuda-emit` dev-dep, `tools/kiss-ref-diff` incl. its lock); `baracuda-cuda-emit` and `baracuda-cuda-parse` follow to 0.38.1 (the Versioning exception above); `fuel-kernel-seam` / `fuel-kernel-seam-types` 0.33.0 -> 0.34.0 (built on unpopped-vocab 0.38.1); test dev-deps `vulkane-slang-emit` / `vulkane-slang-parse` 0.18.0 -> 0.19.0. The graph holds one copy of each: `cargo tree -d --prefix none` lists no `unpopped*`, `fuel-*` or `vulkane-*` package at a second version. `unpopped::ArtifactKind` is `#[non_exhaustive]` since 0.38 (new HIP code-object and SPIR-V variants), so `baracuda-cuda-seam` gains a wildcard arm that declines such an artifact (the CUDA compiler yields only Ptx, Cubin or Stub). unpopped 0.38.3 (after Unpopped#210) was not published when this landed. Host tests: `cargo test --locked -p baracuda-cuda-emit -p baracuda-cuda-parse -p baracuda-cuda-seam --features baracuda-cuda-emit/convert` green (emit 332 lib + 50 + 22 integration, parse 14, seam 17 + 3); clippy `-D warnings` on those crates clean. NOT run on device.

## 0.1.0-alpha.73 - 2026-10-31

Tests and CI only. No library code.

### Changed

- `baracuda-nvjitlink` `link_ptx_to_cubin` (SA-17): a failed `Linker::complete()` used to print and pass; it now panics with the error log. Device-verified sm89 (nvJitLink 13.3): `cargo gpu-test -p baracuda-nvjitlink --features device-tests --test gpu_smoke`, 2 passed, 0 failed, 0 declared skips.
- CI: new `scripts/check-no-nul-bytes.py` step fails on a raw NUL byte in any tracked text file (a backslash-zero mangled by editing tooling compiles but shows only as grep's "Binary file matches"). Prints the population (2443 tracked, 2442 scanned); seen red on an injected NUL, green on the tree. The CodeRipper portfolio job is re-pinned to `ee9c3950c510fae136d316fed3bd9ecda343cede` (coderipper main, workspace 0.9.25, installs 0.9.24).

## 0.1.0-alpha.72 - 2026-10-31

### Changed

- **BREAKING (SA-35):** `Error::CutlassInternal(i32)` is now `Error::KernelInternal(i32)` (the status-code ABI is shared by every bespoke kernel, not only CUTLASS ones); its message reads `kernel internal error (status code N)`. `Error` and `Result` are now defined in `baracuda-kernels-types` (new dependency `thiserror`), and `baracuda_cutlass::{Error, Result}` and `baracuda_kernels::Error` re-export them, so the old import paths and the type identity are unchanged: only code that names the variant `CutlassInternal` or matches the old message text breaks. Fuel, openclownfish and Vulkane mention the variant in 0 files (`git grep` at their `origin/main`; the same grep finds 110 in baracuda). Two commits: the pure rename (114 files), then the move. Ran locally: `DOCS_RS=1 cargo clippy --workspace --all-targets --locked -- -D warnings` clean; a scratch crate (outside the repo, path deps on `baracuda-cutlass` / `baracuda-kernels` / `baracuda-kernels-types`) that imports `baracuda_cutlass::{Error, Result}` and `baracuda_kernels::Error`, matches `Error::KernelInternal`, and passes each as `baracuda_kernels_types::Error` compiles with `cargo check`. NOT run: nvcc builds and device tests (CI covers the compile).

## 0.1.0-alpha.71 - 2026-10-31

### Changed

- **BREAKING (version line):** `unpopped`, `unpopped-vocab`, `unpopped-cpu-c` 0.35.3 -> 0.36.0 (root pins, `baracuda-cuda-emit` dev-dep, `tools/kiss-ref-diff` incl. its lock); `baracuda-cuda-emit` and `baracuda-cuda-parse` follow to 0.36.0 (the Versioning exception above); `fuel-kernel-seam` / `fuel-kernel-seam-types` 0.32.0 -> 0.33.0 (both on `unpopped-vocab` 0.36, so the graph holds one vocab copy: `cargo tree -d` lists no `unpopped*`, `fuel-*` or `vulkane-*` package). `unpopped-slang` ended at 0.35.3: the test-only dev-dep becomes `vulkane-slang-emit` 0.18.0 (`vulkane_slang_emit::Slang`), and `SLANG` left `unpopped::convert`, so `baracuda-cuda-emit` and `baracuda-cuda-parse` gain `vulkane-slang-parse` 0.18.0 as a dev-dep for `tests/convert.rs` (it needs Rust 1.90; dev-dep only, MSRV job unaffected). unpopped 0.37.0 is also published but `vulkane-slang-emit` 0.18.0 and `fuel-kernel-seam` 0.33.0 require `^0.36`, so 0.37 waits for their republish. Host tests: `cargo test --locked -p baracuda-cuda-emit -p baracuda-cuda-parse -p baracuda-cuda-seam --features baracuda-cuda-emit/convert` green (emit 332 lib + 90 integration, parse 14, seam 20). NOT run on device.

## 0.1.0-alpha.70 - 2026-10-31

### Added

- `baracuda-kernels` (feature `mhc`): static-H mHC backward (ROADMAP SA-31, Tier 2 part 1). `HyperConnectionPlan::select_training` + `run_backward(HyperConnectionBackwardArgs)` (gradients of `x_expanded`, the RMSNorm gamma, `h_pre`, `h_post`, `h_res`; f32; must follow a `run` on the same plan; `sinkhorn_iters <= 20`); `baracuda-kernels-sys` gains `baracuda_kernels_mhc_layer_static_bf16_create_training` and `..._backward` (manifest regenerated, additions only, no ABI bump). Device-verified sm_89 (RTX 4070), `cargo gpu-test -p baracuda-kernels --no-default-features --features mhc,device-tests --test hyper_connection_smoke`: 5 passed, 0 failed. Two new references check the plan for the first time against anything but sanity: the f32 forward matches an independent f64 model to 2e-4, and all five backward gradients match central differences of that model (worst error / scale: d_x 3.6e-7, d_gamma 1.0e-7, d_h_pre 4.7e-7, d_h_post 5.4e-8, d_h_res 2.5e-7; B=2, n=4, C=16, 20 iterations).
- Not covered: dynamic-H forward and its backward (the vendored backward is static-H only), `n > 4` in the backward check, f16 / bf16 activations (Tier 3).

### Fixed

- Two defects in the vendored mHC backward, worked around in baracuda's launcher (vendored tree untouched, recorded in `vendor/mhc/VENDOR.md`): (1) upstream `MHCLayer::backward` leaves the gradient of `x_expanded` in two buffers (`d_x_expanded` = aggregate path, `d_x_mixed` = mix path) and never sums them, so its `d_x_expanded` was off by ~7% of scale here; the launcher returns their sum. (2) upstream `sinkhorn_knopp_backward` uses `d - y * sum(d * y)` and omits `1/sum` where the adjoint of `y = x / sum(x)` is `(dy - sum(dy * y)) / sum(x)`; its `d_h_res` was ~3.8x too large. The launcher has its own exact adjoint (`mhc_sinkhorn_backward_exact_kernel`, also checked in pure Python at 1, 2 and 20 iterations, max error 2e-10). Not yet reported upstream.

## 0.1.0-alpha.69 - 2026-10-31

Tests only. No library code.

### Changed

- ROADMAP SA-17 audit pass: the cufile / cutensor / cvcuda / nvcomp / cupti / nvjitlink probe tests now declare a skip when the library is absent (`require_optional!`) instead of passing on both outcomes; `cupti` and `nvjitlink` gain `baracuda-driver` (feature `test-support`) as a dev-dependency. Removed two tests that asserted nothing: `column_parallel_rejects_indivisible_out_features` and `ring_attention_multi_rank_scaffold`.

## 0.1.0-alpha.68 - 2026-10-31

Docs only. No code, no device run.

### Changed

- ROADMAP SA-29: the seven unconsumed kernel helper headers each compile alone for sm_89 (nvcc 13.3, 0 errors, with a failing control); templates are never instantiated, so behaviour stays unverified.

## 0.1.0-alpha.67 - 2026-10-31

### Changed

- **BREAKING (version line):** `unpopped`, `unpopped-vocab`, `unpopped-cpu-c`, `unpopped-slang` 0.34.11 -> 0.35.3 (root pins, `baracuda-cuda-emit` dev-deps, `tools/kiss-ref-diff` incl. its lock); `baracuda-cuda-emit` and `baracuda-cuda-parse` follow to 0.35.3 (the Versioning exception above); `fuel-kernel-seam` / `fuel-kernel-seam-types` 0.31.0 -> 0.32.0 (the first on `unpopped-vocab` 0.35, so the graph holds one vocab copy: `cargo tree -d` shows only `unpopped-vocab 0.35.3`). `baracuda-cuda-parse`: `tree-sitter` 0.26 -> 0.27 (public: `Frontend::parse` returns `tree_sitter::Tree`; 0.27.1 needs Rust 1.90, `baracuda-cuda-parse` does not inherit the workspace 1.88 MSRV). MSRV unchanged at 1.88: the MSRV job's command, run locally under `cargo +1.88.0 build --locked` for the six crates it builds, passes. Host tests green for emit / parse / seam; `cargo gpu-test -p baracuda-cuda-emit --features nvrtc,device-tests`: 443 passed, 0 failed, 0 declared skips (device-verified sm89); clippy `-D warnings` clean.

## 0.1.0-alpha.66 - 2026-10-31

Metadata and docs only. No code, no device run.

### Added

- `README.md` and `readme =` for `baracuda-cuda-emit`, `baracuda-cuda-parse`, `baracuda-cuda-seam`, `baracuda-cuda-vocab`, `baracuda-seam`; `keywords` and `categories` for the first four (ROADMAP SA-50, from releaseant's R5 dry-run quality warnings).

## 0.1.0-alpha.65 - 2026-10-31

Docs only. No code, no device run.

### Changed

- `OP-MATRIX.md` (ROADMAP SA-37, coverage pass): a closing section lists the 37 `baracuda-kernels` `Plan` types (of 293) that had no row, taken from each type's doc comment. The existing rows were not re-audited.

## 0.1.0-alpha.64 - 2026-10-31

### Added

- `baracuda-kernels`: `tests/conv2d_picker_measure.rs` now also measures f16 and bf16 forward (SA-49 item 1; backward still unmeasured, it has no picker). Measured on TUF-LAPTOP, NVIDIA GeForce RTX 4070 Laptop GPU (sm_89), driver 617.42, cuDNN 9.23 / CUDA 13.3, one run, batch 8, mean of 20, pinned `IMPLICIT_GEMM` vs picker (ms): f16 3x3 64ch 56x56 0.591 vs 0.527 (1.12x), 3x3 128ch 28x28 0.358 vs 0.570 (0.63x), 3x3 256ch 14x14 0.485 vs 0.651 (0.74x), 1x1 256->64 0.284 vs 0.392 (0.72x), 7x7 s2 0.502 vs 0.295 (1.70x); bf16 3x3 64ch 0.603 vs 0.737 (0.82x), 3x3 128ch 0.364 vs 0.772 (0.47x), 3x3 256ch 1.508 vs 1.534 (0.98x), 1x1 1.011 vs 1.295 (0.78x), 7x7 s2 2.274 vs 2.607 (0.87x). Picker output is bit-identical to the pinned output in f16 and bf16 (rel diff 0). The f32 table was re-measured in the same run and reproduces alpha.62 within ~10% (3x3 64ch 2.02x vs 1.98x; 1x1 0.18x vs 0.17x), a first variance reading. Reading: in half precision the picker wins on only 2 of 10 cases (f16 64ch 3x3, f16 7x7 s2) and loses on most, so it stays opt-in and default-on is not supported by the data. Single device and run; the bf16 timings (e.g. 7x7 s2 at 2.3 ms) look noisy and want a repeat before being trusted.

## 0.1.0-alpha.63 - 2026-10-30

Docs only. No code, no device run.

### Added

- ROADMAP SA-49: the Conv2d algorithm measurement gap left by alpha.62 (f16 / bf16, backward, other GPUs, more 1x1 and grouped shapes, repeat runs) as a tracked row.

## 0.1.0-alpha.62 - 2026-10-30

### Added

- `baracuda-kernels`: `tests/conv2d_picker_measure.rs` (SA-25, Conv2d half): times the opt-in forward picker against the pinned `IMPLICIT_GEMM` on five shapes, f32 NCHW, batch 8, mean of 20 stream-synchronised runs after one warm-up. Measured on TUF-LAPTOP, NVIDIA GeForce RTX 4070 Laptop GPU (sm_89), driver 617.42, cuDNN 9.23 / CUDA 13.3, one run: 3x3 s1 64ch 56x56: pinned 0.415 ms, picker algo 6 (WINOGRAD) 0.210 ms, 1.98x; 3x3 s1 128ch 28x28: 0.404 vs algo 1 0.233, 1.74x; 3x3 s1 256ch 14x14: 0.439 vs algo 1 0.255, 1.72x; 1x1 s1 256->64 56x56: 0.203 vs algo 1 1.223, 0.17x (picker 6x SLOWER); 7x7 s2 3->64 224x224: 0.436 vs algo 1 0.306, 1.42x. Outputs agree within 5.2e-4 relative to the output scale. Reading: the picker wins on 3x3 and 7x7 but loses badly on 1x1, so it is NOT made the default; the picker takes cuDNN's heuristic ranking (`GetConvolutionForwardAlgorithm_v7`), which is not a timing. Single device, single run, f32 only; f16 / bf16, backward and other GPUs are unmeasured. The test asserts no speed.

## 0.1.0-alpha.61 - 2026-10-30

### Changed

- **BREAKING (version line):** `baracuda-cuda-emit` and `baracuda-cuda-parse` move 0.32.0 -> 0.34.11 so their MAJOR.MINOR follow the `unpopped` release they build against (the Versioning exception above); #288 had repointed them to `unpopped ^0.34.3` and left them on 0.32.0. `unpopped`, `unpopped-vocab` 0.34.3 -> 0.34.11 (workspace pins, `tools/kiss-ref-diff`), `unpopped-cpu-c`, `unpopped-slang` dev-deps 0.34.3 -> 0.34.11. `fuel-kernel-seam` / `-types` stay 0.31.0 (latest on crates.io). Host tests green for emit / parse / seam (332 + others, 0 failed); `cargo gpu-test -p baracuda-cuda-emit --features nvrtc,device-tests`: 443 passed, 0 failed, 0 declared skips (device-verified sm89). ROADMAP SA-48.

## 0.1.0-alpha.60 - 2026-10-30

### Added

- `baracuda-tensorrt-builder`: resize layer (ROADMAP SA-33, remaining layer types, sixth slice). `Network::add_resize(input)`, `Layer::set_resize_output_dims`, `Layer::set_resize_mode`, `InterpolationMode`; the `baracuda-tensorrt-sys` shim gains `trtNetworkAddResize`, `trtResizeSetOutputDimensions`, `trtResizeSetMode`. Device-verified on sm_89 (RTX 4070), TensorRT 10.16.1.11: `cargo gpu-test -p baracuda-tensorrt-builder --features shim,device-tests --test builder_smoke`, 17 passed, 0 failed (1 new): a [1,1,2,2] input resized to [1,1,4,4] replicates exactly under nearest; under linear the output differs from nearest, keeps the corner and stays within the input range (the interpolated values are NOT compared against a CPU reference). Not covered: cubic, scales, coordinate transformation / nearest rounding, dynamic output shape.

## 0.1.0-alpha.59 - 2026-10-30

### Added

- `baracuda-tensorrt-builder`: select layer (ROADMAP SA-33, remaining layer types, fifth slice). `Network::add_select(condition, then_input, else_input)`; the `baracuda-tensorrt-sys` shim gains `trtNetworkAddSelect`. Device-verified on sm_89 (RTX 4070), TensorRT 10.16.1.11: `cargo gpu-test -p baracuda-tensorrt-builder --features shim,device-tests --test builder_smoke`, 16 passed, 0 failed (1 new): `select(a > b, a, b)` equals the CPU elementwise max. Not covered: broadcasting operands; resize.

## 0.1.0-alpha.58 - 2026-10-30

### Added

- `baracuda-tensorrt-builder`: gather layer (ROADMAP SA-33, remaining layer types, fourth slice). `Network::add_gather(data, indices, axis)`; the `baracuda-tensorrt-sys` shim gains `trtNetworkAddGather`. Device-verified on sm_89 (RTX 4070), TensorRT 10.16.1.11: `cargo gpu-test -p baracuda-tensorrt-builder --features shim,device-tests --test builder_smoke`, 15 passed, 0 failed (1 new): rows [3, 1] along axis 0 and columns [2, 0] along axis 1 of a [4, 3] input equal the CPU results. Not covered: gather modes kND / kELEMENT, elementwise batch dimensions, Int64 indices, dynamic indices; select and resize.

## 0.1.0-alpha.57 - 2026-10-30

### Documentation and tests

- ROADMAP SA-13 promoted (P40 hardware exists per CireSnave 2026-10-30); new `docs/sm61-p40-design.md`: which kernels have an sm_61 path (emitter yes, hand-written no), what falls back, NVRTC 12.9 requirement, dp4a/MMVQ question, hardware-free vs hardware steps. New test `baracuda-cuda-emit/tests/sm61_compiles.rs` (dev-dep `baracuda-driver` gains `test-support`): 14 elementwise bodies and 3 reductions x f32/f64/f16/bf16 compile to PTX for sm_61/70/75 (sm_89 control) with NVRTC 12.9.86, 0 failures; needs `BARACUDA_NVRTC_PATH` (declares a skip otherwise). PTX only, NOT run on a P40.
## 0.1.0-alpha.56 - 2026-10-30

### Added

- `baracuda-tensorrt-builder`: static slice layer (ROADMAP SA-33, remaining layer types, third slice). `Network::add_slice(input, start, size, stride)`; the `baracuda-tensorrt-sys` shim gains `trtNetworkAddSlice`. Device-verified on sm_89 (RTX 4070), TensorRT 10.16.1.11: `cargo gpu-test -p baracuda-tensorrt-builder --features shim,device-tests --test builder_smoke`, 14 passed, 0 failed (1 new): a 2x2 window at offset (1,1) of a 4x4 input and a 2x2 sample at stride 2 equal the CPU results (the stride is live, else the second would be [0, 1, 4, 5]). Not covered: the sample mode (wrap / clamp / fill / reflect), dynamic start / size / stride tensors, axes; gather, select and resize.

## 0.1.0-alpha.55 - 2026-10-30

### Changed

- **Breaking (Unpopped dependency jump 0.32.1 -> 0.34.3).** `unpopped`, `unpopped-vocab`, `unpopped-cpu-c` and `unpopped-slang` move to 0.34.3 (the workspace pins, `baracuda-cuda-emit` dev-dependencies and `tools/kiss-ref-diff`), and `baracuda-cuda-seam` moves to `fuel-kernel-seam` / `fuel-kernel-seam-types` 0.31.0 (the first release on `unpopped-vocab ^0.34.3`, so the graph holds one vocab copy). Unpopped 0.34.0 added `ScalarExpr::Exec`, `Stmt::Barrier`, `Place::Alloc` and `KernelFn::{launch, allocs}`, and made `Frontend` `#[non_exhaustive]`: `baracuda-cuda-parse`'s `CUDA` const is now built with `Frontend::new(..)` (field values unchanged), and `baracuda-cuda-emit` treats an `Exec` leaf like `Local` (never packs, never rewritten, a typed `Decline::UnsupportedOp` with `DeclinedOp::Kernel` from the emitter; the plan gate refuses it first through the public API). No `Stmt::Barrier` / `Place::Alloc` match in our crates needed an arm. `new_node_declines` gains an `Exec` leg. Host-only: `cargo test -p baracuda-cuda-parse -p baracuda-cuda-emit -p baracuda-cuda-seam` and `tools/kiss-ref-diff` `cargo check` / `cargo test` pass; NOT run on device. Row 4 (execution scopes, launch shapes, allocations) is not spelled by the CUDA emitter; that is a feature and stays held under the 2026-10-28 seam hold.
## 0.1.0-alpha.54 - 2026-10-30

### Added

- `baracuda-tensorrt-builder`: deconvolution (transposed convolution) layer (ROADMAP SA-33, remaining layer types, second slice). `Network::add_deconvolution` and `Layer::{set_deconv_stride, set_deconv_padding, set_deconv_dilation, set_deconv_num_groups}`; the `baracuda-tensorrt-sys` shim gains `trtNetworkAddDeconvolutionNd` and the setters. `f32` weights laid out `[C, num_output_maps / groups, kernel...]`. Device-verified on sm_89 (RTX 4070), TensorRT 10.16.1.11: `cargo gpu-test -p baracuda-tensorrt-builder --features shim,device-tests --test builder_smoke`, 13 passed, 0 failed (2 new): a 2x2 ones-kernel at stride 2 replicates each input over a 2x2 block (the stride setter is live, else the output would be 3x3); a 2x2 kernel with bias at stride 1 equals the CPU scatter-add. The dilation and group setters are not exercised by a test. Not covered: slice, gather, select, resize and the other layer kinds.

## 0.1.0-alpha.53 - 2026-10-30

### Added

- `baracuda-tensorrt-builder`: convolution and pooling layers (ROADMAP SA-33, remaining layer types, first slice). `Network::{add_convolution, add_pooling}`, `PoolingType`, and `Layer::{set_conv_stride, set_conv_padding, set_conv_dilation, set_conv_num_groups, set_pool_stride, set_pool_padding}`; `baracuda-tensorrt-sys` shim gains the matching `trtNetworkAdd{Convolution,Pooling}Nd` and setter entry points. Kernel and bias weights are `f32`, held by the network until it drops. Device-verified on sm_89 (RTX 4070), TensorRT 10.16.1.11: `cargo gpu-test -p baracuda-tensorrt-builder --features shim,device-tests --test builder_smoke`, 11 passed, 0 failed (3 new): a 2x2 convolution with bias equals the CPU result; a 3x3 ones-kernel with padding 1 gives the CPU box sums (the padding setter is live, else the output would be 1x1); max pooling 2x2 and average pooling 2x2 stride 1 equal the CPU results. Not covered: deconvolution, 3-d pooling shapes beyond what `Dims` carries, int8/fp16 weights, other layer kinds (slice, gather, select, resize, ...).

## 0.1.0-alpha.52 - 2026-10-30

Docs only. No code, no device run.

### Changed

- SA-38 (e): the four executed plans in `docs/superpowers/plans/` (shape-oracle, oracle-kissref-consolidation, int8-reductions, ir-contraction-roles-layout) carry a status line saying they merged (PRs #3, #6/#8, #9, #12) and that their unticked checkboxes are not a progress record. `2026-08-08-silent-skip-migration.md` has no checkboxes and is untouched.

## 0.1.0-alpha.51 - 2026-10-30

Docs only. No code, no device run.

### Changed

- Doc staleness sweep, SA-38 (a), dated records: 39 dated documents under `docs/design/`, `docs/planning/`, `docs/superpowers/`, `docs/fuel-*`, `docs/kiss-*` and two others that describe `baracuda-kernelgen` / `baracuda-kernel-vocab` as in-tree now open with a "Historical record (SA-38)" banner. Their text is unchanged.

## 0.1.0-alpha.50 - 2026-10-30

Docs only. No code, no device run.

### Changed

- Doc staleness sweep, SA-38 (a), live docs: `README.md` and `ARCHITECTURE.md` no longer describe `baracuda-kernelgen` as a workspace crate (it was retired into `unpopped`; the kernel-generation sections now name `baracuda-cuda-emit` / `-parse` / `-vocab` / `-seam` and `baracuda-seam`), and state the real version (0.1.0-alpha.49 was current when checked, not alpha.85) and crate count (75 crates, 73 publishable: `baracuda-kernels-bench` and `baracuda-bench-stats` carry `publish = false`). `OP-MATRIX.md`, `docs/compared-to-cudarc.md`, `docs/compared-to-cust.md` and `tools/kiss-ref-diff/README.md` get the same correction. Dated records under `docs/design/`, `docs/planning/` and `docs/fuel-*` are left as history.

## 0.1.0-alpha.49 - 2026-10-30

Docs only. No code, no device run.

### Changed

- Doc staleness sweep, SA-38 (d), third batch: `PROVENANCE.md` no longer lists fixes as pending that sections 3a-3c apply; `docs/internals/kernel-helpers.md` no longer links the absent `docs/sessions/` prompts.

## 0.1.0-alpha.48 - 2026-10-29

Docs only. No code, no device run.

### Added

- `SECURITY.md` with the portfolio "Supported versions" text (the latest release line gets security fixes; an older line a backport only when it is small; no support period promised).

### Changed

- Doc staleness sweep, SA-38 (d), second batch: `docs/planning/api-freeze/README.md` (R3 / R5 done, the C-ABI gate is built), `docs/backlog-audit-2026-08-27.md` (items 81 / 82 fixed, the CtcLoss conflict annotated), `crates/baracuda-kernels-sys/LICENSE-thirdparty.md` (FA2 defaults), `OP-MATRIX.md` (dangling plan link), `crates/baracuda-kernels/README.md` and `crates/baracuda-kernels-sys/README.md` (`sm90a` is a placeholder, not "stubs").

## 0.1.0-alpha.47 - 2026-10-29

Docs and test housekeeping. No library code, no device run.

### Changed

- Doc staleness sweep, SA-38 (d), first batch: `LESSONS.md` 8.3 (MoE-on-GGUF assertion is live), `docs/planning/foundational/09-half2-packed-simd.md` (first DoD box ticked, the rest marked unverified), `docs/design/2026-08-20-ci-coverage-matrix.md` (toolchain is now pinned to 1.98.0; a self-hosted device runner exists), `docs/design/loader.md` (re-init returns `Err`, does not panic), `docs/design/error-model.md` (all six `LoaderError` variants), `crates/baracuda-cutlass-kernels-sys/README.md` (bias / f32 / f64 / tf32 / s8 / u8 kernels exist), `crates/baracuda-cutlass/README.md` (`Int4GemmPlan` / `BinGemmPlan` ship in `baracuda-kernels`).
- `tests/kernelgen_cli.rs` scratch directory now `env!("CARGO_TARGET_TMPDIR")` instead of `std::env::temp_dir()` (PM condition on #279).

## 0.1.0-alpha.46 - 2026-10-29

### Fixed

- CLI basics (CodeRipper OPS-011). `kernelgen` took ANY argument as its output directory, so `--version` or a mistyped flag wrote 74 files and exited 0: it now handles `-h/--help` and `-V/--version`, and rejects an unknown `-` option or a third positional with exit 2, writing nothing (`tests/kernelgen_cli.rs`). `xtask` handles `--help` / `--version` (it exited 2 with "unknown subcommand: --version"). `tools/kiss-ref-diff` ignored its arguments and launched the on-device run for any of them; it now handles `--help` / `--version` and rejects other arguments with exit 2 before touching the device.

## 0.1.0-alpha.45 - 2026-10-29

### Added

- `Conv2dPlan::with_fw_algo_picker(bool)` + `Conv2dPlan::fw_algo()`: opt-in forward algorithm picker (SA-25, Conv2d half). On, the plan asks `cudnnGetConvolutionForwardAlgorithm_v7` for its ranking and uses the best row that is usable and reported `CUDNN_DETERMINISTIC`, else `IMPLICIT_GEMM`. Off by default: default behaviour, SKU and `PrecisionGuarantee` are unchanged. Forward only; backward stays pinned (`ALGO_1`). The chosen row's math type is not applied to the convolution descriptor.
- `baracuda-kernels-sys`: `cudnnGetConvolutionForwardAlgorithm_v7`, `cudnnConvolutionFwdAlgoPerf_t`, `CUDNN_DETERMINISTIC` / `CUDNN_NON_DETERMINISTIC`, `CUDNN_CONVOLUTION_FWD_ALGO_COUNT` (cudnn feature; foreign cuDNN declarations, which `abi/abi-manifest.tsv` does not list; `check-abi-manifest.py` passes).

## 0.1.0-alpha.44 - 2026-10-29

Docs only. No code, no device run.

### Removed

- `crates/baracuda-kernels-bench/BENCH-sm89.md`: every table cell was `--` (no measured number); the crate README and the root README now point at `BENCHMARKS.md` (SA-25, placeholder half).

## 0.1.0-alpha.43 - 2026-10-29

Docs only. No code, no device run.

### Changed

- Docs only: internal review records updated.

## 0.1.0-alpha.42 - 2026-10-29

### Changed

- **Breaking** (ROADMAP SA-42): `baracuda-cuda-parse` and `baracuda-cuda-emit` move from 0.24.0 to 0.32.0 and build against `unpopped` / `unpopped-vocab` 0.32.1 (and `unpopped-cpu-c`, `unpopped-slang` 0.32.1 as dev-dependencies). `baracuda-cuda-seam` moves to `fuel-kernel-seam` / `fuel-kernel-seam-types` 0.28.0 (caret, as `tests/seam_pin.rs` requires); `tools/kiss-ref-diff` pins 0.32.1. What changed under us between unpopped 0.24 and 0.32, and how this repo answers it:
  - `unpopped::convert` no longer has the CUDA front end (0.30.0): `baracuda_cuda_parse::CUDA` is the `Frontend` now, `crates/baracuda-cuda-emit/tests/convert.rs` uses it, and `baracuda-cuda-parse/tests/convert.rs` gains `slang_and_cuda_lift_to_the_same_ir` (moved from unpopped 43dda06).
  - `ScalarExpr` gains `ConstInt`, `CoordInt`, `Local`, `Pack`, `Extract`, `BitcastPacked` and `Qualified`, and `View` gains `Layout { shape, stride }` (0.32.0). The CUDA emitter does NOT spell any of them: its exhaustive matches take typed declines (`DeclinedOp::Integer`, `Kernel`, `Packed`, `Qualified`; a `Layout` view is `Decline::UnsupportedOp`), so nothing is dropped silently. `assert_views_lowerable` now returns a `Result`. No new emit: CireSnave's hold of 2026-10-28 bars new CUDA parser / emitter features, so SA-46 (spell `Qualified`) stays unbuilt.
  - Structure keys stay `sk6` (the `sk7` batch is KISS#724, still a draft).

## 0.1.0-alpha.41 - 2026-10-28

Docs only. No code, no device run.

### Changed

- ROADMAP SA-42 now says what it waits on: Unpopped deleting its CUDA slice from `convert.rs` (0.30.0, publish held), not the KISS registry repoint, which landed (KISS#514).
- ROADMAP records the CireSnave hold of 2026-10-28 on new CUDA parser / emitter features until the Frontend/Backend seam is settled (see the SA-40 block).

## 0.1.0-alpha.40 - 2026-10-27

### Changed

- **Breaking** (ROADMAP SA-45): `baracuda-runtime` no longer has the `vmm`, `multicast` and `green` modules, and `baracuda-cuda-sys`'s runtime loader no longer has the 24 entries behind them (`cudaMemCreate` / `Map` / `Unmap` / `AddressReserve` / `AddressFree` / `SetAccess` / `GetAccess` and the rest of the VMM set, `cudaMulticast*`, `cudaDeviceCreateGreenCtx` and the green-context set) nor their `PFN_*` types. `cudart64_13.dll` (CUDA 13.3) does not export any of them: virtual memory management, multicast and green contexts are driver-API only, so those wrappers could never work and their tests only ever declared a skip. The working versions are `baracuda_driver::{vmm, multicast, green}`. Nothing in the workspace used the removed items.
- `baracuda-cuda-sys`: the runtime loader's `cuda_launch_kernel_ex` (`cudaLaunchKernelEx`, a C++ header template, not a libcudart symbol) is now `cuda_launch_kernel_ex_c` over the exported `cudaLaunchKernelExC` (`PFN_cudaLaunchKernelExC`); `baracuda_runtime::launch_attr::LaunchExBuilder::launch` uses it, so it works for the first time.

### Tests

- Device-verified on sm_89 (RTX 4070, CUDA 13.3): `cargo gpu-test -p baracuda-runtime --features device-tests --test wave5_smoke`, 8 passed, 0 failed, 0 declared skips. `launch_ex_basic_vector_add` now runs a real vector add through `cudaLaunchKernelExC` (it used to declare a skip), and `runtime_wave5_symbols_resolve` now asserts that EVERY listed runtime entry resolves (it used to pin the 25 that could not). `vmm_end_to_end` and the green-context test are removed with the code they exercised.

## 0.1.0-alpha.39 - 2026-10-26

### Fixed

- `baracuda-cuda-emit`: an `f16` / `bf16` elementwise body with a literal operand of `+ - * /` is declined with a typed `UnsupportedOp { Arith(op) }` instead of emitting source that cannot compile (PM ruling A, follow-up to the f32 constant fix). The emitter spelled `tmp0 / (tmp0 + 1.0)` on `__half` operands, and NVRTC (CUDA 13.3, sm_89) rejects it: `more than one operator "+" matches these operands ... __half + double` (measured for f16 and bf16 alike). Operands that are not literals keep the native infix form; constants in select arms, comparisons and the promote-compute-demote ops (`max`, `min`, ...) are untouched and compile. The golden `f16_const_body_stays_scalar_for_bit_exactness` pinned the uncompilable text `(in0[i] + 1.5)` and a comment that it "promotes through float to double", which holds only for older `cuda_fp16.h`; it is now `half_arithmetic_with_a_literal_is_declined_not_emitted` (both dtypes declined, f32 control emits `+ 1.5f)`, a half body without a literal still emits `(in0[i] + in1[i])`). New `tests/half_const_compiles.rs` compiles 13 half bodies with literals in 3 sizes for both dtypes with NVRTC: 36 compile, 42 are declined, 0 fail; with the decline switched off 42 of them fail with the ambiguous-operator error. Device-verified on sm_89: whole `baracuda-cuda-emit` device suite 438 passed, 0 failed, 0 declared skips; lib tests 332 passed.
- Not changed (recorded as ROADMAP SA-47): half bodies still round every operation to half instead of computing in `f32` and rounding once at the store (the IR's meaning), and constants in float-accumulator contexts (the f16 row-reduce epsilon `rsqrtf((r0 + 1e-5))`) are still `double` literals. Both wait for the FMA / MathFidelity ruling R1.11.

## 0.1.0-alpha.38 - 2026-10-26

### Fixed

- `baracuda-cuda-emit`: an `f32` kernel's constants are `float` literals (`1.0f`, `1e-5f`), not suffix-less C `double`s (PM ruling, board decision 311 Q4 = A). A `double` literal turned `g / (g + 1.0)` with a `float` `g` into double arithmetic rounded to `float` on the store, so the output was not the `float` arithmetic the IR means. `typed::const_f32` spells the value as `v as f32` in Rust's shortest round-trip form with the `f` suffix (NaN and infinities, and finite values beyond the `f32` range, use `NAN` / `INFINITY`); `f64`, `f16` and `bf16` kernels keep the old spelling. Device-verified on sm_89 (RTX 4070): `tests/const_literal.rs`, 2 passed (scalar and `float4` schedules), the diamond `g / (g + 1)` over about 20,000 inputs is bit-identical to host `f32` arithmetic; with the old spelling 3342 of 20000 and 3313 of 20001 outputs differed by one ULP (about 17% on these inputs). Unit tests pin the spelling and its round trip. Changed emitted text, so 18 golden-string tests in `cuda.rs` now expect the suffix (`0.0f`, `1e-5f`, `7.5f`, `+ 1.0f`).
- Still `double`-spelled: constants in `f16` / `bf16` kernels (for example the row-reduce epsilon `r0 + 1e-5`, whose accumulator is a `float`). Not changed here; reported to the PM.

## 0.1.0-alpha.37 - 2026-10-26

### Added

- `baracuda-tensorrt`: the plugin registry (ROADMAP SA-33 row 5, first slice; needs the `shim` feature). `PluginRegistry::{global, creators, creator, load_library, deregister_library}`, `PluginCreatorInfo { name, version, namespace, kind }`, `PluginCreatorKind` and `init_builtin_plugins(logger, namespace)` (`initLibNvInferPlugins` from `nvinfer_plugin_10.dll` / `libnvinfer_plugin.so.10`). The loader resolves `getPluginRegistry` from libnvinfer; the shim reads a creator's name, version and namespace by vtable after identifying the creator interface (`PLUGIN CREATOR_V1` or `PLUGIN CREATOR_V3ONE`) from `getInterfaceInfo()`. Not covered: writing a plugin (an `IPluginV3` implementation) in Rust. Device-verified on sm_89 (RTX 4070), TensorRT 10.16.1.11: `cargo gpu-test -p baracuda-tensorrt --features shim,device-tests --test plugin_smoke`, 3 passed, 0 failed, 0 declared skips: the built-in plugins register and at least five creators are listed with names and a readable interface kind; a listed creator is found by its name / version / namespace and a name nobody registered is not (the lookup finding what the listing shows is the control); a missing plugin library is refused. With the listing returning nothing, two of the three fail. No int8 dot kernel of ours is added.

## 0.1.0-alpha.36 - 2026-10-25

### Fixed

- `baracuda-cuda-seam`: `fuel-kernel-seam` and `fuel-kernel-seam-types` are pinned `0.26.12` (caret) instead of `=0.26.12`. Fuel's own workspace carries newer 0.26 patch releases of the same crates, and an exact pin cannot unify with them: cargo held two copies and `BaracudaSynthesizer` stopped implementing Fuel's `Synthesizer` (E0308 at `lib.rs:275,283`). Proof: a scratch crate depending on `baracuda-cuda-seam` and on `fuel-kernel-seam` 0.26.13 (the 0.26.12 sources re-versioned and patched in) fails to resolve with the old pin ("versions that meet the requirements `=0.26.12` ... conflict with previously selected packages") and, with the caret pins, builds and passes `BaracudaSynthesizer` where Fuel's `Synthesizer` is required; `cargo tree -i fuel-kernel-seam` shows one copy. New test `tests/seam_pin.rs` fails when the pin is `=0.26.12`. Not run on device (no GPU code).

## 0.1.0-alpha.35 - 2026-10-25

### Added

- `baracuda-tensorrt-builder`: the ONNX parser (ROADMAP SA-33 row 4). `OnnxParser::{new, parse, supports_operator, errors}`, `ParserError` and `OnnxParseError` carrying the parser's error list (code, description, node index, node name, operator), and `Network::{input, output}` to reach the tensors a parse creates. The loader resolves `createNvOnnxParser_INTERNAL` from `nvonnxparser_10.dll` / `libnvonnxparser.so.10`; the shim wraps `nvonnxparser::IParser` by vtable, as for the rest of TensorRT. Device-verified on sm_89 (RTX 4070), TensorRT 10.16.1.11: `cargo gpu-test -p baracuda-tensorrt-builder --features shim,device-tests`, 15 passed, 0 failed, 0 declared skips (3 new in `onnx_smoke.rs`): a hand-encoded ONNX model (`Neg` then `Relu`, input and output names and shape read back from the network) is parsed, built, run, and equal to the CPU result element for element; garbage bytes return a non-empty error list while the same builder then parses a valid model; an unknown operator is named in the error, with `supports_operator("Relu")` true as the control. With the parse result ignored, the two error tests fail.

## 0.1.0-alpha.34 - 2026-10-25

### Added

- `baracuda-tensorrt-builder`: optimization profiles (ROADMAP SA-33 row 3). `Builder::create_optimization_profile`, `OptimizationProfile::{set_dimensions, dimensions, is_valid}`, `BuilderConfig::{add_optimization_profile, num_optimization_profiles}`. `baracuda-tensorrt`: `Engine::profile_shape`, `ExecutionContext::{set_optimization_profile_async, optimization_profile}` and `OptProfileSelector`. Device-verified on sm_89 (RTX 4070), TensorRT 10.16.1.11: `cargo gpu-test -p baracuda-tensorrt-builder --features shim,device-tests`, 12 passed, 0 failed, 0 declared skips (4 new in `profiles_smoke.rs`): one dynamic-batch engine runs at batches 2, 5, 8 and 1 against a CPU reference and reports its min / opt / max shapes; a shape outside the profile is rejected with the in-range maximum accepted as the control; a two-profile engine refuses batch 6 on profile 0, runs it after `set_optimization_profile_async(1)`, and rejects profile 2; an inconsistent profile (min > max) is refused by `add_optimization_profile` while a valid one returns index 0. With `set_optimization_profile_async` ignoring its index, `contexts_switch_between_two_profiles` fails.

## 0.1.0-alpha.33 - 2026-10-25

### Added

- New crate `baracuda-tensorrt-builder` (ROADMAP SA-33, builder row): `Builder`, `BuilderConfig` (memory-pool limits, builder flags, optimization level), `Network` with layers for elementwise, activation, unary, matrix multiply, constant (`f32` / `i32`, weights kept alive until build), shuffle (reshape and transposes), reduce, softmax, concatenation, cast and identity, and `Builder::build_serialized`, whose plan `Runtime::deserialize_engine` loads. The shim gained the matching `trtBuilder*`, `trtConfig*`, `trtNetwork*`, `trtLayer*` and `trtTensor*` symbols; the loader resolves `createInferBuilder_INTERNAL`. The API needs the `shim` feature. Device-verified on sm_89 (RTX 4070), TensorRT 10.16.1.11: `cargo gpu-test -p baracuda-tensorrt-builder --features shim,device-tests`, 8 passed, 0 failed, 0 declared skips; each network's output is compared with a CPU reference (elementwise sum, matmul + ReLU, constant * x then sqrt, softmax, transpose + reduce, concatenation), and a network with no outputs fails to build while an identical one with an output builds.
- Not yet in the builder (later SA-33 rows): optimization profiles, the ONNX parser, INT8 calibration, the plugin registry, convolution / pooling and the remaining layer types.

### Fixed

- `baracuda-tensorrt`: the logger callback took TensorRT's severity as a Rust enum by value, so an out-of-range value from C++ would have been undefined behaviour (Pip review of #262). `trtLogCallback` now takes an `i32`; `severity_from_raw` maps `0..=4` and reports anything else as `InternalError`. Tests: `severity_from_raw_maps_every_documented_value_and_clamps_the_rest` and `trampoline_accepts_an_out_of_range_severity` (calls the trampoline with 99).

### Fixed

- `baracuda-tensorrt`: the logger callback took TensorRT's severity as a Rust enum by value, so an out-of-range value from C++ would have been undefined behaviour (Pip review of #262). `trtLogCallback` now takes an `i32`; `severity_from_raw` maps `0..=4` and reports anything else as `InternalError`. Tests: `severity_from_raw_maps_every_documented_value_and_clamps_the_rest` and `trampoline_accepts_an_out_of_range_severity` (calls the trampoline with 99).

## 0.1.0-alpha.32 - 2026-10-25

Docs only. No code, no device run.

### Changed

- `OP-MATRIX.md` (ROADMAP SA-37, partial): `RepeatPlan` lists bf16, `InterpolatePlan` lists f16 / bf16, `ArgsortPlan` documents the multi-block radix path above 1024, the adaptive-pool note says the bit-exact bespoke plans shipped, strided siblings are marked shipped (4 `_strided_run` symbols for each of rms_norm, layer_norm, softmax, log_softmax, flip, roll, permute), and the header carries the current version and says which rows were re-checked. Each claim was checked against the code at `origin/main`.
- ROADMAP SA-37 / SA-38 record what is done and what is still open.
- Internal due-diligence review records added (board 286).


## 0.1.0-alpha.28 - 2026-10-25

### Added

- `baracuda-tensorrt`: a safe `Logger` (ROADMAP SA-33, first row). The shim gained `trtLoggerCreate` / `trtLoggerDestroy`, a C++ `ILogger` that calls a Rust closure; `Logger::new(closure)` and `Logger::stderr(min)` wrap it, `Runtime::with_logger(Arc<Logger>)` keeps it alive for the runtime's life, and a panic in the closure is caught at the boundary. TensorRT keeps one logger per process and ignores a second one while a builder or runtime exists (its own warning, "logger ... differs from one already registered"), so every `Logger` shares one process-wide `ILogger` that is never freed and fans each message out to the live `Logger`s; a dropped logger can therefore never be left dangling inside TensorRT. Design change: the dangling-logger crash itself was NOT reproduced (`a_later_logger_survives_the_first_one_being_dropped` passes on the old per-`Logger` design too, so it is not evidence of a fix). What is demonstrated is the routing defect: `every_live_logger_hears_a_message_from_any_runtime` fails on the old design ("the other live logger heard no error") and passes on this one. Device-verified against TensorRT 10.16.1.11 on sm_89 (RTX 4070): `cargo gpu-test -p baracuda-tensorrt --features shim,device-tests`, 6 passed, 0 failed, 0 declared skips; with the trampoline's call to the closure removed, `logger_forwards_messages_to_the_closure` fails.

### Fixed

- `baracuda-tensorrt-sys`: the Windows loader looked for `nvinfer64_10.dll`, but TensorRT ships `nvinfer_10.dll`, so the runtime never loaded on Windows and every TensorRT device test skipped. It now tries `nvinfer_<major>.dll` first.
- `Runtime::with_null_logger` is documented as refused by TensorRT 10 (measured on 10.16: `NullHandle`); use `Runtime::with_logger`.

### Build notes

- The shim compiles against the NVIDIA/TensorRT `v10.16` headers (commit `52399f555c2f80cb690a4a558b604e1a5f227e7c`, Apache-2.0) with the `TRT_*_ENTERPRISE` version macros supplied by `-D`. The runtime is NVIDIA's `tensorrt-cu13-libs` 10.16.1.11 wheel (licence: Proprietary), linked at run time and never vendored or redistributed. See `crates/baracuda-tensorrt/NOTICE.md`.

## 0.1.0-alpha.27 - 2026-10-25

Docs only. No code, no device run.

### Changed

- GPU tests are described as gated behind the `device-tests` feature, not `#[ignore]` (ROADMAP SA-38b): `README.md`, `baracuda-nvimagecodec` README, `baracuda-tensorrt/AUDIT.md`, `docs/UNVERIFIED-HARDWARE.md`. Checked: no `#[ignore]` attribute remains in the tree (0 line-anchored hits).
- `docs/abstention-list-and-provenance-vocab-2026-07-20.md` is OFFICIAL (CireSnave blessed it as drafted, decision 283, SA-3).
- `docs/fdx-successor-baracuda-position-2026-07-20.md` records the four gaps Fuel raised (inline scale, nested scale, zero-point operand, packing order) (SA-4).
- `docs/UNVERIFIED-HARDWARE.md` section A lists, per test, whether it needs two NVIDIA GPUs and why none runs on the one-GPU Windows laptop (SA-21).
- ROADMAP: SA-3, SA-4, SA-9, SA-20, SA-21, SA-24 updated with the 2026-10-25 rulings; new row SA-46 (spell `Qualified`).

## 0.1.0-alpha.25 - 2026-10-25

### Added

- `baracuda-cuda-emit` 0.24.0 spells the three typed IR nodes Unpopped 0.23/0.24 added (ROADMAP SA-43, SA-44), in the new `typed` module. **Fma**: `__fmaf_rn` / `__fma_rn`, one rounding; f16 / bf16 decline. **Cast**: the CUDA conversion intrinsics with the rounding direction in the name (`_rn` / `_rz` / `_rd` / `_ru`), float to integer saturating with NaN to 0 (explicit guard on the 64-bit and double-source paths, where the intrinsics return the type's minimum), narrow integer targets clamped, `ClampFinite` clamping in double before narrowing. **Bitcast**: the `__*_as_*` reinterpret intrinsics. Anything outside the v1 table declines with a typed `Decline`. Device-verified on sm_89 (RTX 4070): `tests/typed_exprs.rs`, 6 tests, every output bit-compared with Unpopped's oracle over 50-edge-value inputs in all four rounding modes.

### Changed

- **Breaking (pre-1.0 minor):** `unpopped`, `unpopped-vocab` and the `unpopped-cpu-c` / `unpopped-slang` dev-dependencies 0.22.0 -> 0.24.0; `baracuda-cuda-emit` and `baracuda-cuda-parse` 0.22.0 -> 0.24.0. `ScalarExpr` / `PatternError` gained `Fma`, `Cast`, `Bitcast`, so every exhaustive match in the emitter, its fuzz test and the walkers got arms.
- `baracuda-cuda-seam`: `fuel-kernel-seam` and `fuel-kernel-seam-types` `=0.26.12` (first release on `unpopped-vocab` 0.24). The whole graph now holds one `unpopped-vocab`; with 0.25.10 (vocab ^0.22) it held two and `baracuda-cuda-seam` did not compile. `baracuda-types` carries `unpopped-vocab`, so the whole lockstep family moves together.

### Fixed

- Workspace `cargo clippy --workspace --all-targets` is clean on Rust 1.98: 12 lints in 9 targets (a `clone_on_copy` in two tests that exist to prove `Clone` is derived, now `allow`ed with that reason; a redundant borrow, a manual range check, dead code, indexed loops, an unused import and two constant `assert!`s in the seam tests, now `const` blocks).

### Device evidence for the unpublished alphas (.17-.25)

- **.20 SA-12 and .21 SA-28: NOT RUN ON DEVICE (no sm_61 hardware; race not demonstrated or fixed-proven).**
- Device-verified on sm_89: .22 (pad backward modes), .24 (SA-17 tests), .25 (Fma / Cast / Bitcast).
- No GPU code: .17, .18, .19, .23.

## 0.1.0-alpha.24 - 2026-10-25

### Fixed

- Tests that asserted nothing now assert (ROADMAP SA-17). `baracuda-driver` `wave18_smoke`: the multicast granularity must be a nonzero power of two and a created object must have a non-null handle. `baracuda-runtime` `wave5_smoke` `runtime_wave5_symbols_resolve` discarded every loader `Result`; it now pins the exact set of 25 loader entries that cannot resolve (`KNOWN_UNRESOLVABLE`) so the set cannot change silently. Device-verified on sm_89 (RTX 4070).

### Found

- ROADMAP SA-45: 25 `baracuda-cuda-sys` runtime loader entries name symbols that `cudart64_13.dll` does not export (`cudaMemCreate` / `cudaMemMap` / `cudaMemAddressReserve` and the rest of the VMM set, `cudaMulticast*`, `cudaDeviceCreateGreenCtx` and the green-context set, `cudaLaunchKernelEx`, which is a header inline over the exported `cudaLaunchKernelExC`). The `baracuda-runtime` VMM / multicast / green-context / launch-ex wrappers over them can never work, and their tests always declare-skip.

### Device evidence for the unpublished alphas (.17-.24)

- **.20 SA-12 and .21 SA-28: NOT RUN ON DEVICE (no sm_61 hardware; race not demonstrated or fixed-proven).**
- Device-verified on sm_89: .22 (pad backward modes) and .24 (tests above). No GPU code: .17, .18, .19, .23.

## 0.1.0-alpha.23 - 2026-10-25

### Fixed

- Rustdoc: 172 broken intra-doc links across 23 crates repaired (unresolved links, public docs linking private items, `crate::driver` function/module ambiguity); doc text only, no code change (ROADMAP SA-18).

### Changed

- CI: new step `cargo doc --locked --no-deps --workspace --keep-going` under `DOCS_RS=1` (no nvcc), so the `[workspace.lints.rustdoc]` deny now covers every member, not just the 12 driver-free crates.

## 0.1.0-alpha.22 - 2026-10-25

### Added

- `PadBackwardPlan` now covers `Reflect`, `Replicate` and `Circular` (ROADMAP SA-30), f32 / f16 / bf16 / f64. A deterministic gather-adjoint (one thread per `dx` cell, fixed summation order, f32 accumulator for f16 / bf16) rather than an atomic scatter, so results are bit-stable run to run. `Reflect` with `pad_low` or `pad_high` > `extent - 1` on an axis of extent > 1 returns `Unsupported` from `select()`. New C ABI: `baracuda_kernels_pad_modes_backward_{f32,f16,bf16,f64}_{run,can_implement}` (8 symbols, ABI manifest updated). Device-verified on sm_89 (12 tests in `pad_backward_modes_smoke.rs`); the old "non-constant mode is rejected" test was replaced by the over-pad decline.

## 0.1.0-alpha.21 - 2026-10-25

**.21 SA-28: NOT RUN ON DEVICE (no sm_61 hardware; race not demonstrated or fixed-proven).**

### Fixed

- `baracuda_smem_reduce.cuh`: `block_reduce_{sum,max,min}_{f32,f64}` now read `warp_buf[0]` into a register and `__syncthreads()` before returning (ROADMAP SA-28). Back-to-back reductions on one `warp_buf` (softmax, log-softmax: max then sum) could rewrite it before a slow warp read the first result. Costs one extra barrier per reduction. Race not demonstrated on device; verified by `nvcc -ptx` compile.

## 0.1.0-alpha.20 - 2026-10-25

**.20 SA-12: NOT RUN ON DEVICE (no sm_61 hardware; race not demonstrated or fixed-proven).**

### Changed

- `baracuda-cuda-emit`: honour `KernelPlan::half_arith() == HalfArith::ViaF32` (sm_61, ROADMAP SA-12). The packed `__half2`/`__nv_bfloat162` vector paths are skipped on such targets and the scalar kernel (f32 math) is used; `Cuda::effective_count_width` follows, so the contract's count unit stays truthful.

### Docs

- ROADMAP: CireSnave's 2026-10-24 ruling that Baracuda also owns the CUTLASS parser and emitter for Unpopped (rows SA-40..SA-42).

## 0.1.0-alpha.19 - 2026-10-24

### Changed

- `.gitattributes`: workspace-wide `*.cu text eol=lf` (ROADMAP SA-19); previously only the
  emitter goldens were pinned. Blobs were already LF, so no content change.

## 0.1.0-alpha.18 - 2026-10-24

### Changed

- Dropped the `[patch.crates-io] baracuda-kernels-types` path patch (ROADMAP SA-2): the
  fuel-kernel-seam 0.25.10 envelope no longer pulls it from the registry.

## 0.1.0-alpha.17 - 2026-10-24

No API or behaviour change; docs only. Spec-to-roadmap audit (PM task, CireSnave's idea): all 176 tracked `.md` docs were diffed against `ROADMAP.md`; 39 rows (SA-1 .. SA-39) were added for outstanding work that had no roadmap row, plus a list of work that docs still show open but has merged. 8 rows need a CireSnave decision (SA-36, the upstream LICENSE asks, was PM-approved and filed). `ROADMAP.md`'s own stale statements were corrected (header version, the retired `baracuda-kernelgen` 589/0 figure, the api-freeze "Open" list). Many other docs contradict the code; they are listed in SA-38 and not fixed here.

## 0.1.0-alpha.16 - 2026-10-24

**Published 2026-10-25** by the PM: all 70 crates live at 0.1.0-alpha.16 (read back from crates.io), tag `v0.1.0-alpha.16` at `eabec4ab`, built from a clean `git archive` of that commit; `baracuda-cuda-emit`/`-parse` 0.22.0 were already live. alpha.17-21 are not published.

**Behaviour change (numeric results change): the f16 / bf16 dense GEMM accumulates in f32 end to end.**

- **Fixed: use-after-destroy of a cached cuBLAS handle in the `gemm_dense` facade.** The facade pools cuBLAS handles per CUDA context, keyed by the context's address. A destroyed context's address is reused by the next `cuCtxCreate`, so a handle bound to the dead context was revived. A caller that makes a fresh context per call (Fuel's `CudaInvoker`) got `INTERNAL` (5) on every call after the first, on any dtype and shape; it looked shape-dependent only because the first call of each process passes. The pool now keys on `cuCtxGetId` (unique, never reused), falling back to the address only when the id is unavailable. Every consumer that creates and destroys contexts was exposed, not only Fuel. Regression test `dense_gemm_fresh_context` (40 fresh-context calls): before the fix `[0, 0, 0, 5, 5, 5, 5, 5, 0, 5, ...]`, after, all 0. Contexts destroyed mid-process now leave their pool slot claimed; after 8 distinct contexts further ones take the transient create/destroy path (correct, slower).
- **Fixed: f16 / bf16 `gemm_dense` lost f32 accumulation at large `k`.** On a default-math handle cuBLAS may split K across blocks and reduce the partials in the output dtype. Measured against an f64 reference (uniform [-1, 1) inputs, RTX 4070 Laptop sm_89, cuBLAS 13.5.1, max abs error over max|ref| against the error of just rounding the exact result to the output dtype): f16 m32 n1024 k4096 4.2e-4 vs floor 3.2e-4; bf16 m64 n1024 k8192 3.4e-3 vs 1.8e-3; m = 1 and k <= 2048 were already on the floor. The f16 / bf16 entry points now set `CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION` on every call (and the f32 / f64 ones reset the pooled handle to default math, because handles are shared across dtypes); every measured cell then sits on the floor. Outputs of f16 / bf16 GEMMs at large `k` change (they get more accurate). Test `dense_gemm_half_floor` is the repeatable floor check.
- **New, opt-in fast path:** `baracuda_kernels_gemm_dense_set_allow_reduced_precision_reduction(1)` (and the getter `baracuda_kernels_gemm_dense_allow_reduced_precision_reduction()`) restore cuBLAS's reduced-precision split-K reduction, process-wide. Two added symbols, no ABI bump.
- **Cost of the accurate default** (RTX 4070 Laptop, cuBLAS 13.5.1, CUDA events, median of 7 x 50 launches per cell, default mode vs the new mode in the same process, zero-filled operands, n = 4096 unless stated, ratio = new / default): decode m = 1 / 8 / 128 at k 4096 and 11008: 1.00 (one f16 cell, m1 k4096, read 1.13 against 1.00 for bf16 in the same run: noise); m32 n1024 k4096 and m64 n1024 k8192: 0.88 to 1.02; prefill m512 k4096 1.07-1.08, m512 k11008 1.10, m2048 k11008 1.04, m2048 k4096 1.00. Worst case about 10%, on m = 512 prefill. One device and one run: laptop GPU, not a quiet-box measurement.

## 0.1.0-alpha.15 - 2026-10-24

`baracuda-cuda-seam` moves `fuel-kernel-seam` and `fuel-kernel-seam-types` from 0.24.0 to 0.25.10 (the registry release Fuel published; both crates stay at the same version so the graph holds one copy of the types crate). Publish set: `baracuda-cuda-seam` alone.

## 0.1.0-alpha.14 - 2026-10-24

No API or behaviour change; tests only. The 74 file-level `#![allow(clippy::...)]` in `baracuda-kernels/tests` (needless_range_loop, identity_op, erasing_op, approx_constant, neg_cmp_op_on_partial_ord) now carry their justification as `reason = "..."` (same text, taken from the comment above each), which CodeRipper 0.9.20 reads; it reported all 74 as "has no reason".

## 0.1.0-alpha.13 - 2026-10-24

No API or behaviour change; CI only. The advisory `portfolio` job is repinned from CodeRipper `d14a22b6` (0.9.14) to `e40c8557` (0.9.20), which installs CodeRipper with `cargo check` instead of a link, to clear the "linking with cc failed" errors on `baracuda-kernels` and `baracuda-kernels-bench` under `DOCS_RS=1`.

## 0.1.0-alpha.12 - 2026-10-24

Docs only. `PROVENANCE.md` section 6 now records the maker and licence of `assets/barracuda.png`: made by CireSnave with GPT-4o (C2PA manifest), licence per OpenAI's row Terms of Use, which assign output rights to the user (quoted verbatim; replaces "unknown: pending CireSnave"). No code change.

## 0.1.0-alpha.11 - 2026-10-24

No API or behaviour change; CI only. The advisory `portfolio` job is repinned from CodeRipper `a48fc6cc` to `d14a22b6` (0.9.14), whose `portfolio.yml` sets `DOCS_RS=1` for the sweep step. At `a48fc6cc` the sweep ran `baracuda-kernels-sys`'s `build.rs` without it (no nvcc on the runner), so 7 crates (flashinfer, flashinfer-sys, kernels, kernels-bench and others) reported "no result can be trusted" (run 40097415583). `build.rs` honours `DOCS_RS` (build.rs:207) and skips nvcc, so those crates are now analysed statically only; the sweep does not build the CUDA code.

## 0.1.0-alpha.10 - 2026-10-24

No API or behaviour change; `baracuda-kernels` test-target clippy, family D (numeric lints), and the CI gate: `clippy baracuda-kernels (DOCS_RS, all features, tests)` now runs `--all-features --tests -- -D warnings` (0 errors, was 789 at alpha.6). Basis per site: 25 `unusual_byte_groupings` hex seeds re-grouped (digits unchanged, asserted equal as integers); 28 `excessive_precision` float literals shortened and 10 `approx_constant` literals replaced by `std::f{32,64}::consts::{FRAC_1_SQRT_2,FRAC_2_SQRT_PI}`, each verified to denote the identical f32/f64 value by exact rational round-to-nearest-even of the old and new literal (no value changes). Not rewritten, file-level `#![allow]` with a stated reason: `identity_op` / `erasing_op` (17 files; spelled-out integer layout terms such as `1 * cols`, `+ 0`) and `approx_constant` for 4 arbitrary `3.14`/`3.14159` test values (not pi; replacing would change the data).

## 0.1.0-alpha.9 - 2026-10-24

No API or behaviour change; `baracuda-kernels` test-target clippy, family C (non-numeric structure lints). Rewritten with identical semantics: `if_same_then_else` in the fmin/fmax references (`b.is_nan() || a < b`), `manual_memcpy` x2 (`copy_from_slice`), `manual_slice_size_calculation` (`size_of_val`), `chunks_exact_to_as_chunks`, `multiple_bound_locations`, `wrong_self_convention` (`to_descriptor` -> `descriptor` in `conv_cudnn_ffi_smoke`), and the `unused_mut` / `let_and_return` they exposed. File-level `#![allow]` with a stated reason where the lint would change behaviour or obscure the test: `needless_range_loop` (42 files, parallel-buffer reference models), `manual_clamp` (5 files, `max().min()` returns the bound for NaN like device `fmaxf`/`fminf`, `clamp` would propagate NaN), `neg_cmp_op_on_partial_ord` (4 files, `!(err <= tol)` is deliberately true for NaN). `--all-features --tests` errors 213 -> 98, all numeric (`excessive_precision` 36, `unusual_byte_groupings` 25, `identity_op` 20, `approx_constant` 14, `erasing_op` 3).

## 0.1.0-alpha.8 - 2026-10-24

No API or behaviour change; `baracuda-kernels` test-target clippy, family B (`clippy::unnecessary_cast`): 308 casts removed. Every one is a same-type cast clippy proved identical (278 `*mut c_void` -> `*mut c_void` on `stream.as_raw()`, 15 `i32` -> `i32`, 13 `usize` -> `usize`, 2 `i64` -> `i64`), so no value, width or rounding changes. Follow-on `unused_parens` / `unused_imports` from the removals fixed. `--all-features --tests` errors 521 -> 213 (`--keep-going`, alpha.8 tree).

## 0.1.0-alpha.7 - 2026-10-24

No API or behaviour change; `baracuda-kernels` test-target clippy, family A (mechanical, non-numeric): `unused_parens`/`double_parens`, `let_and_return`, `useless_vec`, `unused_mut`, `unused_braces`, `unused_imports`, `doc_lazy_continuation`, `redundant_closure`, `manual_range_contains`, `manual_is_multiple_of` (asserts on non-zero divisors), and the `selective_scan_bw_smoke` snake-case renames (test fn `selective_scan_bw_missing_dD_when_d_given_errors` is now `..._missing_d_d_when_d_given_errors`). `--all-features --tests` errors 789 -> 521 (`--keep-going`, alpha.7 tree); numeric families (casts, float precision, byte groupings, identity ops) follow in their own PRs.

## 0.1.0-alpha.6 - 2026-10-24

No API change. `baracuda-kernels` `--all-features` lib is clippy-clean and gated by a new CI step: `#[derive(Debug)]` on 84 public Args/Plan types (`missing_debug_implementations`), 54 redundant `stream.as_raw() as *mut c_void` casts dropped, `dA_ptr`..`dD_ptr` renamed to snake case, one doc-list indentation fixed. `--all-features --tests` stays open: with the lib clean, cargo now reaches the ~180 integration-test targets, which report >1000 further errors (see ROADMAP).

## 0.1.0-alpha.5 - 2026-10-24

Docs only. `PROVENANCE.md` section 6 records `assets/barracuda.png` (AI-generated, C2PA GPT-4o; licence "unknown: pending CireSnave", board 267). No code change.

## 0.1.0-alpha.3 - 2026-10-24

No API change. `baracuda-kernels-sys`: six cuDNN conv facade macros now carry a real `# Safety` doc section (were `# Safety:` inline), one redundant cast dropped, and `probe_windows_versioned_root` in `build.rs` is gated to Windows (dead code on other hosts with `cudnn`). CI gates clippy for the `-sys` crates with `--all-features --tests` and for `baracuda-kernels --tests`.

## 0.1.0-alpha.2 - 2026-10-24

`baracuda-cuda-seam`: `fuel-kernel-seam` and `fuel-kernel-seam-types` `0.23.0` -> `0.24.0` (the 0.24 seam crates no longer depend on `baracuda-kernels-types`). No API change; no ABI change.

## 0.1.0-alpha.1 - 2026-10-23 (BREAKING: the single pre-beta.0 window: R2 retrofit, R3 explicit re-export list, R5 removals)

Version `0.1.0-alpha.1` allocated by the PM (second number moves: a breaking change pre-1.0). `baracuda-cuda-emit` / `baracuda-cuda-parse` keep Unpopped's number (0.22.0). The C ABI is untouched: `ABI_VERSION` stays 1 and `scripts/check-abi-manifest.py --base` reports `+0 -0 ~0` against main.

- **Breaking, R2:** `BatchPagedPrefillDescriptor`, `FlashDecodingDescriptor` and `GgufMmvqDescriptor` (the only 3 of 257 kernels `*Descriptor` structs that ever grew a field, README 7.3) are `#[non_exhaustive]`. Struct literals no longer compile outside the crate: use `GgufMmvqDescriptor::new(nrows, ncols, block_format)` (+ `.with_w_start_byte_offset(..)`), `BatchPagedPrefillDescriptor::new(batch_size, total_num_rows, num_qo_heads, sm_scale, paged_kv)` (+ `.with_causal(..)` / `.with_enable_kv_split(..)`; both default `false`), and the existing `FlashDecodingDescriptor::new` / `new_gqa` / `with_scale`. The other 254 descriptors are frozen as-is. 26 in-repo literals migrated.
- **Breaking, R3:** `baracuda-kernels-types` no longer glob re-exports `unpopped_vocab::*`; it re-exports an explicit list (83 names: everything the workspace uses through this path plus the seven Fuel uses). A name outside that list that you used through `baracuda_kernels_types::` must now come from `unpopped-vocab` or be added to the list. Guarded by `tests/fuel_reexport_paths.rs`.
- **Breaking, R5:** removed the 8 deprecated Rust items: `Adaptive{Avg,Max}Pool{1,2,3}dPlan::derived_kernel_stride` (6; it only ever returned a poison value), `baracuda_nccl::Communicator::nranks` (use `world_size()`), `baracuda_npp::adds_32f_in_place` (use `baracuda_npp::signal::add_32f_in_place`). Two tests that asserted the poison value were removed with them.
- **Consequence for Fuel (found while bumping):** `fuel-kernel-seam 0.23.0` requires `baracuda-kernels-types ^0.0.1-alpha.147`, which `0.1.0-alpha.1` does not satisfy, so a graph containing `baracuda-cuda-seam` now also resolves a second, registry copy of `baracuda-kernels-types 0.0.1-alpha.158` (and its dependencies). It builds (the Cargo.lock shows both), but the two copies are different crates; `fuel-kernel-seam` needs a release whose requirement admits `0.1`.
- **CI/scripts made version-robust (PM A'):** the duplicate copies make a bare `-p baracuda-build` (also `-core`, `-cuda-sys`, `-driver`, `-kernels-types`, `-types`) ambiguous. The doc step, the all-features clippy step, the driver clippy step and `device-tests.yml` derive the workspace version from `crates/baracuda-types/Cargo.toml` and use `-p NAME@$WSVER`; the MSRV loop, `scripts/check-each-feature.py` and `scripts/publish.ps1` qualify each crate with its own metadata version (cuda-emit/parse have a different number). Nothing is hand-edited per bump. Ran locally: all-features clippy, driver clippy, doc, MSRV build under 1.88, and each-feature shard 1/4 (42 pairs, 0 failed).
- **Checked:** `DOCS_RS=1 cargo check --workspace --tests --all-features`; `tools/kiss-ref-diff` check; ABI gate; negative control for R3 (dropping `OpCategory` from the list makes `fuel_reexport_paths` fail to compile). Not run on a device.

## 0.0.1-alpha.165 - 2026-10-23 (API-freeze: R2 measured, R3 guard test, C-ABI deprecation convention)

Workspace alpha.165 (PM to confirm at gate). Docs, a tool and one test; no behaviour change.

- **R2 (PM ruling (b)):** `docs/planning/api-freeze/README.md` section 7.3, `r2-growth.tsv` and `tool/r2growth.py.txt`: 3 of the 257 kernels `*Descriptor` structs ever grew a pub field (`BatchPagedPrefillDescriptor`, `FlashDecodingDescriptor`, `GgufMmvqDescriptor`); those become `#[non_exhaustive]` + `new()` + `with_*` in the beta.0 breaking window, the other 254 are declared frozen-as-is in writing. Method, controls and limits are in section 7.3.
- **R3 guard:** `baracuda-kernels-types/tests/fuel_reexport_paths.rs` fails to compile if any of the seven names Fuel uses (`ElementKind`, `OperandDesc`, `ArchSku`, `TargetId`, `MAX_RANK`, `OpCategory`, `structure_key_token`) stops resolving at `baracuda_kernels_types::`. Passes today through the glob; negative control: an unresolved name makes it fail to compile. The glob replacement itself waits for the beta.0 window.
- **C-ABI deprecation convention:** `/// Deprecated since <version>: ...` on an exported symbol's docs; `scripts/check-abi-manifest.py` records it in a fifth manifest column (format 2). Deprecating is not an ABI break, but the column must be regenerated. Controls (throwaway repo): adding the line fails until `--update`, then shows the version and passes `--base` without a bump.

## 0.0.1-alpha.164 - 2026-10-23 (C-ABI version integer and manifest guard; API-freeze R4)

Workspace alpha.164 (PM to confirm at gate). Additive.

- **Added:** `baracuda_kernels_abi_version()` (exported from `kernels/abi_version.cu`), `BARACUDA_KERNELS_ABI_VERSION` in `kernels/include/baracuda_abi.h` (a C consumer compares it with what the loaded library returns), Rust `baracuda_kernels_sys::{ABI_VERSION, abi_version(), check_abi(), AbiMismatch}`. The ABI version is an independent integer (SONAME-style, now `1`), bumped by hand only when the C/FFI ABI of `baracuda-kernels-sys` or `baracuda-cutlass-kernels-sys` breaks; it is not the crate version, which moves every release.
- **Guard:** `abi/abi-manifest.tsv` (5717 exported `baracuda_*` symbols with a signature hash) and `scripts/check-abi-manifest.py`, run in CI: Rust constant == header value; manifest == sources; with the base commit, no symbol removed/changed unless `ABI_VERSION` rose. Negative controls run in a throwaway repo: edited signature (manifest stale, then updated without a bump: both FAIL; with a bump: PASS), removed symbol without/with a bump (FAIL/PASS), added symbol (PASS, no bump), const != header (FAIL). Limit: it sees signature text, not a changed documented contract (aliasing, stride meaning, workspace formula); those still need a human bump.
- **Not done:** `check_abi()` is not yet called automatically by `baracuda-kernels` (the Rust crates link the library statically, so a mismatch can only occur for a C consumer or a separately built library); the symbol was compiled with nvcc and read back (`1 == header`) but `cargo test` of the full kernels-sys link was not run.

## 0.0.1-alpha.163 - 2026-10-23 (cuda-emit: the 5 reachability helpers decided)

Workspace alpha.163 (PM to confirm at gate). Docs only. Decision on the `baracuda-cuda-emit` helpers CodeRipper reported: `emit_coord_unravel_helper`, `emit_dtype_promote_helper`, `emit_cast_helper` are KEPT as public API (re-exported at the crate root, exhaustively tested, and their output is what Unpopped's `ondevice` validation compiles; the design is `docs/design/ir-translation-hub.md` phases 1 and 2c); `emit_unravel_offset_fn` and `CAST_MATRIX_DTYPES` are private and reached only through them. Nothing removed. The three now say so in their docs.

## 0.0.1-alpha.162 - 2026-10-23 (docs: second CodeRipper sweep rows)

Workspace alpha.162 (PM to confirm at gate). Docs only: ROADMAP rows for the sweep that now covers every workspace member (reachability 753, did-not-run crates). No code change.

## 0.0.1-alpha.161 - 2026-10-23 (baracuda-cuda-seam is publishable)

Workspace alpha.161 (PM to confirm at gate). Requested by the Fuel lane: `baracuda-cuda-emit` 0.22.0 has no `seam` feature (it moved out at 0.16.1), and `BaracudaSynthesizer` lives in `baracuda-cuda-seam`.

- **Change:** `publish = false` removed from `baracuda-cuda-seam`; `fuel-kernel-seam{,-types}` 0.22.4 -> 0.23.0 (both published today; the pair must stay the same version). `baracuda-cuda-emit`'s description no longer calls the seam crate unpublished.
- **Checked:** `cargo test -p baracuda-cuda-seam` 17 passed; `cargo check --tests --features nvrtc` clean; `cargo package --locked -p baracuda-cuda-seam` verifies against the registry (baracuda-cuda-emit 0.22.0, baracuda-driver/-types/-kernels-types alpha.158, fuel-kernel-seam 0.23.0). No path or git dependency. On-device tests (`device-tests`) were not run.
- **Publish set:** `baracuda-cuda-seam` alone; every dependency is already on crates.io.

## 0.0.1-alpha.160 - 2026-10-23 (CI: repin the advisory CodeRipper check)

Workspace alpha.160 (PM to confirm at gate). CI only. `portfolio.yml` repinned `789b0122` -> `a48fc6cc` (coderipper#127: the sweep now covers every workspace member, so `reachability` / `unused-*` run on a virtual workspace).

## 0.0.1-alpha.159 - 2026-10-23 (clippy burn-down: baracuda-kernels lib is clean and gated)

Workspace alpha.159 (PM to confirm at gate). No behaviour change.

- **Clippy:** `baracuda-kernels` lib (default features) went from 40 errors to 0: 20 `collapsible_if` and 8 `manual_is_multiple_of` (machine-applied, plus the same lints in feature-gated code and `baracuda-kernels-sys/build.rs`), `chunks_exact*` -> `as_chunks*` (hand-written: clippy's own suggestion for the `_mut` case does not compile), 6 `extra_unused_type_parameters` kept with a stated `reason` (they are feature-off stubs or feature-gated arms whose signature must match), `contains`, a needless `return`, a doc indent. The CI step `clippy nvcc crates` now includes `baracuda-kernels`.
- **Honesty note on the alpha.158 dangling-pointer fix:** the existing device suite `affine_strided_smoke` (stride-2 in/out) reaches the strided path and passes on the OLD code too: the dead stack temporary is not overwritten, so no on-device test can discriminate old from fixed, and none was written. The evidence for the bug is the rustc lint `dangling_pointers_from_temporaries` (4 sites -> 0) and the host read in `baracuda_affine.cuh::launch_affine_strided`.

## 0.0.1-alpha.158 - 2026-10-23 (fix: dangling host pointers in affine/sdpa strided paths; clippy on the nvcc -sys crates)

Workspace alpha.158 (PM to confirm at gate). Stacked on #229 (alpha.157).

- **Bug fix, affected versions:** introduced by #210 (alpha.138), which made `TensorRef`/`TensorMut` fields private behind by-value accessors; alpha.137 read the fields directly and was fine. Published `baracuda-kernels` versions carrying it (crates.io sparse index read 2026-10-23): alpha.138, .139, .140 and .147 (the only ones of alpha.138 to .153 on the index). Any caller passing a non-contiguous input/output to `AffinePlan` reaches the strided path, so this is normal use, not an edge case; the host read is of a dead stack temporary.
- **Fix (real UB):** `AffinePlan::run`'s strided path took `args.input.shape().as_ptr()` / `.stride().as_ptr()`; those accessors return arrays BY VALUE, so the pointers dangled the moment each statement ended, and `launch_affine_strided` reads them on the host (`shape_host[d]`). Same in `SdpaPlan`'s strided path for the mask strides (that FFI currently ignores `stride_mask`, so latent there). Both now bind the arrays first. The rustc lint `dangling_pointers_from_temporaries` had been flagging all four sites.
- **Fix:** `gemm_dense_cublas_facade.rs` handle pool uses an inline `const { .. }` block instead of a named interior-mutable `const` (clippy `declare_interior_mutable_const`); same behaviour.
- **CI:** new step `clippy nvcc -sys crates (DOCS_RS, no CUDA)` for `baracuda-kernels-sys`, `baracuda-cutlass-sys`, `baracuda-cutlass-kernels-sys` (`-D warnings`).

## 0.0.1-alpha.157 - 2026-10-23 (CodeRipper baseline: SUP-004 and lint-suppression)

Workspace alpha.157 (PM to confirm at gate). No behaviour change.

- **SUP-004:** the 4 `include_str!` sites that reached into a sibling crate's `tests/kernels/vector_add.ptx` now read a copy inside their own crate (nvjitlink test; 3 `baracuda` examples), so a packaged crate builds them. Copies are byte-identical to `baracuda-driver` / `baracuda-runtime`'s files.
- **lint-suppression:** `reason = ...` on the 3 `cfg_attr(.., allow(unused_variables))` sites (cutlass `plan.rs`, `flash_sdpa.rs`, `flash_sdpa_backward.rs`).

## 0.0.1-alpha.156 - 2026-10-23 (docs: CodeRipper baseline rows)

Workspace alpha.156 (PM to confirm at gate). Docs only: ROADMAP rows for the first advisory CodeRipper sweep (SUP-004, lint-suppression, licence, and the three rules that could not run). No code change.

## 0.0.1-alpha.155 - 2026-10-23 (CI: advisory CodeRipper portfolio check)

Workspace alpha.155 (PM to confirm at gate). Stacked on #226 (alpha.154). No code change.

- **CI:** new `portfolio` job in `ci.yml` calling `ciresnave/coderipper/.github/workflows/portfolio.yml@789b0122` (pinned SHA, coderipper#125). Advisory and non-blocking per CireSnave 2026-10-23; not a required context, no rule silenced.
- **CI:** the MSRV job's transitional second name `MSRV 1.85 (driver-free surface)` is removed (the PM swapped the required context to `MSRV (driver-free surface)` on main after #226).

## 0.0.1-alpha.154 - 2026-10-23 (dependency pass #130: libloading 0.9, MSRV floor 1.88)

Workspace alpha.154 (PM to confirm at gate). `baracuda-cuda-emit` / `baracuda-cuda-parse` stay at 0.22.0.

- **Change:** `libloading` 0.8 -> 0.9 (`baracuda-core` is its only real user); `loader.rs` passes `*candidate` for the `AsFilename` bound. `libloading::Error` is reshaped upstream, so `LoaderError::Libloading` wraps a different error type (source-compatible for `?`/`#[from]` callers; matching on the inner error's variants is not). 0.8.9 remains in the lock only through `clang-sys` <- `bindgen` (build tooling).
- **Breaking (MSRV):** the declared floor `rust-version` 1.85 -> 1.88 (libloading 0.9 requires it; CireSnave 2026-10-08 permits raising it). Applies to baracuda-{build, core, cuda-emit, cuda-vocab, types, types-derive}.
- **Removed:** the unused `libloading` declaration from 23 `-sys` crates (each mentioned it only in comments; 0 `libloading` uses in their `src`/`build.rs`).
- **CI:** the MSRV job now builds under 1.88.0 and reports under two names from one matrix job: `MSRV (driver-free surface)` (new) and `MSRV 1.85 (driver-free surface)` (the still-required context, transitional until an admin swaps the required context; then delete the old matrix entry).
- **Checked:** `cargo +1.88.0 build --locked` on those 6 crates; `DOCS_RS=1 cargo check --locked --workspace` excluding baracuda-kernels{,-sys}.

## 0.0.1-alpha.153 - 2026-10-23 (cuda-emit / cuda-parse 0.22.0: track Unpopped 0.22.0)

Workspace alpha.153 (PM to confirm at gate). `baracuda-cuda-emit` 0.21.0 -> 0.22.0 and `baracuda-cuda-parse` 0.21.0 -> 0.22.0, matching the Unpopped release they work with. Breaking (0.n is the major pre-1.0).

- **Change:** `unpopped`, `unpopped-vocab`, `unpopped-cpu-c`, `unpopped-slang` 0.21.0 -> 0.22.0 (workspace, cuda-emit dev-deps, `tools/kiss-ref-diff` incl. its lock).
- **Adapted:** `Cuda::supports_dtype` returns `DtypeSupport` instead of `bool`. Both former `false` cases (U32, the index-load-only dtype, and any dtype with no `scalar_ctype`) are `Unsupported`, this backend's own scope; Cuda reads no target vocabulary here, so it never answers `NotExpressible`. Its test now asserts `.is_supported()` for the spellable set and `== Unsupported` for U32. `baracuda-cuda-parse` needs no source change.
- **Publish note (`scripts/publish.ps1`):** a dev-dependency that carries a version must be on the index too. `baracuda-nvrtc` dev-depends on `baracuda-driver` (-> `baracuda-cuda-sys`), so publishing `baracuda-cuda-emit` at a new lockstep version needs types-derive, types, core, build, nvrtc-sys, cuda-sys, driver, nvrtc first (found when alpha.152 was published for emit 0.21.0).

## 0.0.1-alpha.152 - 2026-10-23 (cuda-emit / cuda-parse 0.21.0: track Unpopped 0.21.0)

Workspace alpha.152 (PM to confirm at gate). `baracuda-cuda-emit` 0.20.2 -> 0.21.0 and `baracuda-cuda-parse` 0.20.1 -> 0.21.0, matching the Unpopped release they work with. Breaking (0.n is the major pre-1.0).

- **Change:** `unpopped`, `unpopped-vocab`, `unpopped-cpu-c` and `unpopped-slang` move 0.20.13 -> 0.21.0 (workspace, cuda-emit dev-deps, `tools/kiss-ref-diff`). Unpopped 0.21.0 is the per-device decline (exactness records name the kernel hash they were baked against; `contract_with_exactness` takes `Measured`).
- **No source change needed:** nothing in this repo calls the changed exactness entry points (`contract_with_exactness`, `ExactnessLedger`, `DeviceStamp`, `MeasuredOn`: 0 hits in `crates/` and `tools/`; the same grep finds them in unpopped f0f25620). `cargo test -p baracuda-cuda-emit -p baracuda-cuda-parse -p baracuda-cuda-seam` passes, and `-p baracuda-cuda-emit --features convert` passes (emit 328 unit, 50 contract, 22 jit, 5 fuzz).

## 0.0.1-alpha.151 - 2026-10-23 (cuda-seam: registry fuel-kernel-seam 0.22.4, structural region ids)

Workspace alpha.151 (PM to confirm at gate). `baracuda-cuda-emit` stays 0.20.2. Non-breaking.

- **Change (#117):** `baracuda-cuda-seam` now depends on `fuel-kernel-seam` and `fuel-kernel-seam-types` `0.22.4` from crates.io instead of a git rev, and `region_op_id` hashes the region structure (`OpTag`, `OpAttrs::region_key()`, children, in an exhaustive `PatternNode` walk) instead of its `Debug` rendering. Kernel ids change once; scalar values no longer reach the id, so two regions differing only in a scalar share one kernel id (#115). The crate stays `publish = false`.
- **Test:** `a_scalar_value_changes_the_region_id` is inverted to `a_scalar_value_does_not_change_the_region_id`; the per-field injectivity test drops its `scalars` row.

## 0.0.1-alpha.150 - 2026-10-22 (sys/types: drop false #![no_std])

Workspace alpha.150 (PM-allocated). `baracuda-cuda-emit` stays 0.20.2. Non-breaking.

- **Fix (#143, #144):** removed `#![no_std]` from `baracuda-ozimmu-sys`, `baracuda-transformer-engine-sys`, `baracuda-flashinfer` and `baracuda-types`. Each depends on a std crate (`baracuda-cuda-sys`/libloading, `baracuda-kernels`, `unpopped-vocab`), so the attribute never held on a no_std-only target. No code used anything std-only; `cutlass-sys`, `cutlass-kernels-sys`, `kernels-sys` and `flashinfer-sys` have no std deps and keep it.

## 0.0.1-alpha.149 - 2026-10-22 (docs: device lane is not running)

Workspace alpha.149 (proposed; PM allocates at gate). `baracuda-cuda-emit` stays 0.20.2. Docs only; no crate source changed, non-breaking.

- **Docs:** `docs/DEVICE-TESTS.md` states that no self-hosted runner exists for this public repo, every device job is skipped, and nothing in the device lane has run since the runner went away; local `gpu-run` results are LOCAL-ONLY.

## 0.0.1-alpha.148 - 2026-10-22 (CI: feature-gated kernel device tests)

Workspace alpha.148 (proposed; PM allocates at gate). `baracuda-cuda-emit` stays 0.20.2. CI only; no crate source changed, non-breaking.

- **CI:** new `device-tests-kernel-features.yml` runs the feature-gated `baracuda-kernels` device tests that previously compiled empty (10 feature sets, 55 test binaries, 257 tests by static census). Its first `workflow_dispatch` result is not yet verified.

## 0.0.1-alpha.147 - 2026-10-22 (AWQ padded-layout tests; Marlin repack advisory)

Workspace alpha.147 (proposed; PM allocates at gate). `baracuda-cuda-emit` stays 0.20.2. Tests and docs only; no API change.

- **Advisory (Marlin):** `gptq_to_marlin_repack` produced a buffer that is NOT in Marlin's layout in every release from `0.0.1-alpha.64` (Phase 48, which introduced it) through `0.0.1-alpha.145`; it was fixed in alpha.146 (#218). Any weights repacked by those versions and fed to `Int4MarlinGemmPlan` give wrong results (measured: ~75% of output cells wrong at M=1, N=K=4096). Repack them again with alpha.146 or later. No crash or error signalled it. Whether any shipped consumer called it is not known to us.
- **Tests:** `awq_reference` now also covers group size 64, `IC/group_size % 8 != 0` (the kernel's padded `zeros`/`scales` rows) and `M > 128`, each with the corrupted-scale control. 7 of 7 pass on the RTX 4070 (sm_89).
- **Docs:** `Int4AwqGemmArgs` documents the padded OC-major layout formula.

## 0.0.1-alpha.146 - 2026-10-22 (BREAKING: Marlin packer is real; Marlin/AWQ tested numerically)

Workspace alpha.146 (proposed; PM allocates at gate). `baracuda-cuda-emit` stays 0.20.2.

- **Breaking:** `repack` now returns `Err` for `OC % 64 != 0` (it used to return a wrong layout), and the public const `MARLIN_PERM_LEN` changes from 64 to 1024. Weights repacked by any earlier version are NOT in Marlin's layout and must be repacked.
- **Fix:** `gptq_to_marlin_repack` was a stub. It packed nibbles row-major with an identity permutation and an identity scale permutation, so its output was not Marlin's layout. It now applies upstream's `_perm` / `_scale_perm` reshuffle (`Layer.pack` in `marlin/__init__.py`). Measured on the RTX 4070 (sm_89): with the old packer the new reference test mismatches 3100 of 4096 cells at M=1, N=K=4096; with the new one all three shapes match in every cell. `repack` now also rejects `OC % 64 != 0`. `MARLIN_PERM_LEN` is now 1024 (was a placeholder 64).
- **Tests:** `tests/marlin_reference.rs` and `tests/awq_reference.rs` compare kernel output with a dequantise-then-GEMM reference built from the unpacked weights (M=1/16, N=K=4096 and 1024, group 128; AWQ with random zero-points), plus a corrupted-scale control per shape. The old finite/zero-weight smokes are removed. Before this, `marlin`/`awq` were off in every CI and device-runner build, so these tests compiled to empty binaries.
- **CI:** the self-hosted `device-tests.yml` now runs the Marlin/AWQ tests with `--features marlin,awq,device-tests`; `ci.yml` type-checks them on every PR.
- **Docs:** `Int4AwqGemmArgs` now states the OC-major memory layout the kernel reads for `scales` / `zeros` (the `[IC/group_size, OC]` shape label does not describe it). API unchanged.

## 0.0.1-alpha.145 - 2026-10-21 (cuda-emit: top-1 with indices no longer panics; unpopped 0.20.13)

Workspace alpha.145 (proposed; PM allocates at gate). `baracuda-cuda-emit` 0.20.1 -> 0.20.2 (its own PATCH counter; builds against unpopped 0.20.13).

- **Fix:** `baracuda-cuda-emit` panicked generating a top-1 with indices (`row_sort_indices` / `row_topk`, outputs `[R,1]`) at the RowSort `Both` backstop (`oi.bcast.is_empty()` on out_idx, two sites). `OperandKey.bcast` is the FRAME mask: a `[R,1]` output against the `[R,K]` frame sets its bit while `contig` stays `Contig`. The check now uses `contig == Contig && !flipped` (as the Im2Col output check already did). Red-first test `topk_both_k_out_1_generates_for_the_size_1_out_axis`; the generated top-1 kernel was also run on an RTX 4070 against a host argmax (64 rows, 0 mismatches, tie resolves to the lower index).
- **Deps:** `unpopped`, `unpopped-vocab`, `unpopped-cpu-c`, `unpopped-slang` 0.20.1 -> 0.20.13 (the repro needs it: on 0.20.1 unpopped's own `plan.rs` check rejects the shape first).

## 0.0.1-alpha.144 - 2026-10-20 (ROADMAP: bench run-to-run spread finding; quiet-box suite refresh row)

Workspace alpha.144 (proposed; PM allocates at gate).

- ROADMAP only: (1) the cholesky row now includes four runs of the real `benches/linalg.rs` (cholesky N256 372-516 us, N512 784-1153 us; `lu` N512 1009-1024 us, 1.2x faster than PyTorch): the harness does not reproduce the alpha.141 rollup's 1.65 ms, so that run was a uniformly slow session; cholesky is at parity at N256 and ~1.4-2x slower at N512; (2) new row "Bench run-to-run spread on this box": 1.3-1.4x within a session, 3x vs the rollup run, added CPU load and GPU clocks did not explain it, cause NOT found, idle-vs-loaded comparison not done; (3) new row "Whole-suite benchmark refresh on a QUIET box" with its preconditions and procedure.

## 0.0.1-alpha.143 - 2026-10-20 (Linalg cholesky: first rollup value retracted; potrf_direct micro-bench)

Workspace alpha.143 (proposed; PM allocates at gate).

- **Correction:** the alpha.141 rollup's `cholesky` row (f32 N256 1.65 ms, N512 3.46 ms; 0.26x / 0.17x of PyTorch) and the alpha.142 ROADMAP row built on it ("4-6x slower") were one noisy observation and are retracted: the same plan on the same box measures N256 540 us / N512 1.13 ms (0.78x / 0.51x). New `benches/potrf_direct.rs` (publish=false bench crate, now depends on baracuda-kernels-sys) times `CholeskyPlan::run` against a direct `cusolverDnSpotrf`, per-call events vs pipelined wall-clock: plan vs direct <= 7%, discipline <= 5%, the op is host-launch-bound; the remaining 1.2-2x vs the frozen PyTorch number is unexplained (torch is not installed on the box, so PyTorch was not re-run in session). ROADMAP row rewritten; a correction note added above the generated rollup in BENCHMARKS.md. Run was NOT quiet (Balanced plan, GPU at 1605/3105 MHz, other lanes' cargo processes).

## 0.0.1-alpha.142 - 2026-10-20 (ROADMAP: Linalg cholesky perf row (measured, uninvestigated))

Workspace alpha.142 (proposed; PM allocates at gate).

- ROADMAP: new perf row for `CholeskyPlan` at 0.17-0.26x of PyTorch (alpha.141 rollup, noisy box, single observation per cell), with the evidence, the min-vs-median check, the three untested hypotheses and the next step. Docs only.

## 0.0.1-alpha.141 - 2026-10-20 (bench rollup regenerated at alpha.140; Linalg (cholesky, lu) added)

Workspace alpha.141 (proposed; PM allocates at gate).

- Regenerated the auto-generated `BENCHMARKS.md` rollup from a fresh whole-suite run (20 CSV-emitting benches, `--quick`, `--features sm89,cudnn`, one continuous `gpu-run` hold): 456 cells, 68 op families (was 452 / 66), 0 families dropped, 4 new cells = Linalg `cholesky` and `lu` at f32 N256 / N512 vs the frozen PyTorch baseline (baracuda 0.26x / 0.17x / 0.70x / 1.01x of PyTorch: `PyTorch_ns / baracuda_ns`). `hyper_connection` emits no rows (needs the `mhc` feature). NOT a quiet run: Balanced power plan, other lanes' cargo processes running, laptop GPU at 1605 of 3105 MHz SM clock; run conditions are in the PR. Across the 452 cells common with the previous table the baracuda column moved by a median 1.275x slower, but the cuBLAS reference cells in the same run moved 1.77x and the cuDNN ones 1.23x slower, so box state, not a kernel change, explains the shift; do not read cross-version deltas from this table. ROADMAP's benchmark row updated.

## 0.0.1-alpha.140 - 2026-10-19 (BREAKING: MatrixRef/MatrixMut/VectorRef fields are private; validated constructors)

Workspace alpha.140 (proposed; PM allocates at gate).

- **BREAKING (API):** `MatrixRef`, `MatrixMut` and `VectorRef` (baracuda-kernels-types, re-exported by baracuda-cutlass and baracuda-kernels) no longer have public fields. Build with `MatrixRef::new(data, rows, cols, ld)` / `MatrixMut::new(..)` / `VectorRef::new(data, len, stride)`, which return `Err(ViewError)` for a negative dimension / ld / stride or a slice shorter than the layout-independent floor (`rows * cols` logical elements, counted in slots for packed S4/U4/Bin; `(len-1)*stride + 1` for a vector). The plan that consumes the matrix still checks the exact footprint of its layout (row- or column-major, byte-counted for packed operands). Read back with `.data()` / `.rows()` / `.cols()` / `.ld()` (`VectorRef`: `.data()` / `.len()` / `.stride()`; `MatrixMut` also `.data_mut()`). `unsafe ::new_unchecked` exists for callers that have proved their own footprint. A struct literal no longer compiles. Migration: `MatrixRef { data, rows, cols, ld }` -> `MatrixRef::new(data, rows, cols, ld)?`; `m.ld` -> `m.ld()`. Fuel (the only known downstream) pins baracuda-kernels-types alpha.116 and has 3 literals in fuel-cuda-backend/src/cutlass.rs to migrate when it bumps; coordinated with the fuel lane.
- Mechanical migration: `privatize_views.py --matrix` rewrote 264 literals in 37 files; ~390 field reads fixed from rustc E0616 spans (`fix_reads.py`, now also for the Matrix/Vector types, driven over every (crate, feature) pair of baracuda-kernels-types, -cutlass, -kernels, -kernels-bench and -examples). Stated limits: device-verified only for the 30 test binaries that use these types (16 kernels, 14 cutlass; 261 tests, 0 failed), not the whole 520-binary kernels suite; type-checks only for every other feature.

## 0.0.1-alpha.139 - 2026-10-19 (every declared feature now compiles; CI builds each one)

Workspace alpha.139 (proposed; PM allocates at gate).

- Every cargo feature of every workspace crate now compiles, and a new CI job (`each-feature-check`, 4 shards, `scripts/check-each-feature.py`) builds each (crate, feature) pair on its own with `DOCS_RS=1` (167 pairs, derived from `cargo metadata`, so new features join automatically). Before the fixes the script reported failing pairs (18 by my count, accumulated over the runs made while fixing, not from one clean run of origin/main): `baracuda-kernels` `mhc`, `xformers_blocksparse`, `xformers_sparse24` (missing `c_void` / `map_status` imports), `ring_attention` (missed by the alpha.138 private-field migration), and `awq`, `bnb_nf4`, `mamba`, `ring_attention`, `xformers_blocksparse`, `xformers_sparse24` of `baracuda-kernels-sys` (73 undocumented FFI fns under `missing_docs`); `baracuda-examples` `cutlass-smoke` (missing `GemmArgs::bias`) and `forge-hello` (build.rs ignored `DOCS_RS`); `baracuda-kernels-bench` `cuda_l2` (build.rs ignored `DOCS_RS`; bench used removed driver APIs); `baracuda-tensorrt` / `baracuda-tensorrt-sys` `shim` (`extern "C"` without `unsafe`, edition 2024). All fixed; no behaviour change in any default build.
- `scripts/check-feature-coverage.sh` now also fails if `ci.yml` stops running `scripts/check-each-feature.py` (mutation-checked: a comment-only mention does not satisfy it). Stated limit: this type-checks (`cargo check --all-targets`), it does not build kernels or run anything; a feature that truly needs the toolkit must be listed in `NEEDS_TOOLKIT` (currently empty).

## 0.0.1-alpha.138 - 2026-10-19 (BREAKING: TensorRef/TensorMut fields are private; validated constructors; bias vector bounds)

Workspace alpha.138 (proposed; PM allocates at gate).

- **BREAKING (API):** `TensorRef` / `TensorMut` (baracuda-kernels-types) no longer have public fields. Build a view with `TensorRef::new(data, shape, stride)` / `::contiguous(data, shape)` (same for `TensorMut`), which return `Err(ViewError)` when the shape/stride pair reaches outside the slice (packed S4/U4/Bin counted in slots via the new `elements_per_slot::<T>()`); read them back with `.data()` / `.shape()` / `.stride()` (`TensorMut` also `.data_mut()`). `unsafe TensorRef::new_unchecked` / `TensorMut::new_unchecked` remain for offset views (ContiguizePlan's `source_offset`). A struct literal no longer compiles (`compile_fail,E0451` doctest), so a safe API can no longer hold an out-of-bounds view. Closes the follow-up to alpha.135. Migration: `TensorRef { data, shape, stride }` -> `TensorRef::new(data, shape, stride)?`; `v.shape` -> `v.shape()`. `baracuda-kernels` re-exports `ViewError`.
- Mechanical migration with the scripts in `tools/soundness/` (`privatize_views.py`: 5927 literals in 490 files, 3 more by hand; `fix_reads.py` + `loop_reads.py`: ~2900 field reads fixed from rustc E0616 spans). Fuel is unaffected (it pins baracuda-kernels-types alpha.116 and uses none of these types).
- Also fixed: the fp8 / int4 / bespoke-int GEMM bias `VectorRef` only had its `len` compared with N, never its slice (the epilogue could read past it); now `check_vector`. ViewError's Display text no longer contains a run of spaces.
- Bias over-read, exact scope: the bias epilogue of `Fp8GemmPlan` (`Bias`, `BiasRelu`, `BiasGelu`, `BiasSilu`; E4M3/E5M2, RCR and RRR), `Int4GemmPlan` (S4/U4, RCR and RRR, same four `Bias*` epilogues, f32 or i32 bias) and the bespoke RRR backend of `IntGemmPlan` (S8/U8, same four `Bias*` epilogues, f32 or i32 bias) read `bias[0..N]` from the bias slice without checking that the slice holds N elements (the bespoke int RRR path did not even compare `bias.len` with N, and none of these three `run()`s called `can_implement` before alpha.135). The CUTLASS-backed `IntGemmPlan` RCR path and the float GEMM argument validator in baracuda-cutlass (plan.rs) already checked `bias.data.len() >= N`. Introduced with the sm_89 GEMM dtype matrix (commit c471106d, 2026-05-13, workspace alpha.16 era); fixed in alpha.138.
- Stated limits of alpha.138: the full 520-binary device suite was run once on the migration and NOT repeated end to end after the four fallout fixes and the bias change (the 18 affected binaries were re-run green); the cargo features `mhc`, `xformers_blocksparse` and `xformers_sparse24` do not compile on origin/main (pre-existing) so code behind them was not compile-checked here.

## 0.0.1-alpha.137 - 2026-10-18 (types-derive: real compile_fail doctests; drop unused trybuild)

Workspace alpha.137 (proposed; PM allocates at gate).

- `derive_device_repr` docs claimed compile_fail doctests that did not exist and `trybuild` was declared in the workspace but unused. Added three real `compile_fail` doctests (no repr, enum, non-DeviceRepr field; each verified to fail for the intended reason) and removed the unused `trybuild` workspace dependency.

## 0.0.1-alpha.136 - 2026-10-18 (BREAKING: async host copies and PreparedGroupedGemm::run are unsafe fns)

Workspace alpha.136 (proposed; PM allocates at gate).

- **BREAKING (API):** `DeviceBuffer/DeviceSlice::copy_from_host_async`, `copy_to_host_async` (baracuda-driver, baracuda-runtime), `copy_h_to_d_2d_async` (driver + runtime), driver `memcpy3d` `copy_from_host_async` and `baracuda_cutlass::PreparedGroupedGemm::run` are now `unsafe fn` with a `# Safety` contract. They borrowed the host slice only for the call, but with pinned memory the DMA runs after the call returns, so safe code could free or mutate the host buffer under an in-flight copy. Soundness fix; call sites need `unsafe { .. }` and must keep the host memory alive and untouched until the stream is synchronized. Affected-from: baracuda-driver/runtime alpha.2, baracuda-cutlass alpha.6.
- Proof: `compile_fail,E0133` doctests on the driver async copies (a safe call no longer compiles).

## 0.0.1-alpha.135 - 2026-10-18 (BREAKING (stricter validation): every plan bounds-checks its tensor views; fixes safe-API out-of-bounds read/write)

Workspace alpha.135 (proposed; PM allocates at gate).

- **BREAKING (behaviour):** every kernels plan now rejects a launch whose `TensorRef`/`TensorMut`/`MatrixRef` shape+strides reach past the `DeviceSlice` behind it (`Error::BufferTooSmall` / `InvalidProblem`). Previously the safe `run()` bounded buffers only by element count, so `shape=[N], stride=[2]` over an N-element slice read/wrote N-1 elements past it (reproduced on an RTX 4070: 32/64 elements clobbered or leaked). Soundness fix; affected-from baracuda-kernels alpha.26.
- Scope: 172 `can_implement` fns (script `tools/soundness/insert_check_fits.py`), 48 plan files / 89 `run()` fns that had no `can_implement` (`insert_run_checks.py`, dense `numel` check, stride-aware for 3 loss plans), `bin`/`fp8`/`int4`/bespoke-`int` GEMM (no buffer check at all, `run()` now calls `can_implement`), `ContiguizePlan` bounds `source_offset` + strides, packed S4/U4/Bin views counted in slots. Counts of `view_check::check_*` call sites: 0 on origin/main, 952 across 218 files now.
- baracuda-kernels-types: new `TensorRef/TensorMut::new` / `::contiguous` (validated, return `ViewError`), `required_len()`, `required_len(shape, stride)`. The public struct fields stay (making them private is a separate later change).
- Tests: `soundness_tensor_view_bounds` (5, red on origin/main) and `soundness_family_views` (17, one per op family). `flash_decoding_smoke` validation case now sizes its buffer for the strided reach.

## 0.0.1-alpha.134 - 2026-10-16 (cuda-sys: layout assertions; fix 5 drifted FFI struct layouts)

Workspace alpha.134 (proposed; PM allocates at gate).

- Found by comparing size_of/align_of with CUDA 13.3 headers: cudaPointerAttributes 24->56 (runtime wrote past it), cudaResourceViewDesc 48->112 (safe baracuda-runtime wrappers passed a short struct that C reads), CUdevSmResource +flags, CUlaunchAttributeValue/CUlaunchAttribute align 8. New src/layout.rs asserts 60 structs at compile time.

## 0.0.1-alpha.133 - 2026-10-16 (cufft: device test for strided PlanMany; docs)

Workspace alpha.133 (proposed; PM allocates at gate).

- Added strided_c2c_columns_match_contiguous (advanced data layout), documented that NULL embeds ignore stride/dist, ROADMAP cuFFT row marked already exposed.

## 0.0.1-alpha.132 - 2026-10-16 (api-freeze: restore ROPE_DEFAULT_BASE visibility)

Workspace alpha.132 (proposed; PM allocates at gate).

- Census re-run found ROPE_DEFAULT_BASE hidden by an orphaned doc(hidden) left by #185; removed it.

## 0.0.1-alpha.131 - 2026-10-16 (lint: collapse no-reason allow attributes)

Workspace alpha.131 (proposed; PM allocates at gate).

- Removed 394 dead too_many_arguments allows; FFI naming allows collapsed to one reasoned crate-level allow; the rest carry reasons.

## 0.0.1-alpha.130 - 2026-10-16 (Retire #[ignore] in the 21 remaining library crates behind device-tests)

Workspace alpha.130 (proposed; PM allocates at gate).

- baracuda-{cudf,cudnn,cufft,cufile,curand,cusolver,cusparse,cutensor,cuvs,cvcuda,megatron,nccl,npp,nvcomp,nvimagecodec,nvjitlink,nvjpeg,nvml,nvrtc,nvshmem,tensorrt} device tests (53 `#[ignore]`) move behind a per-crate `device-tests` feature, run by the self-hosted device runner. Missing optional libraries (cuDNN, libcudf, cuVS, nvImageCodec, ...) are now declared skips (`require_optional!`) instead of panics. Ran on RTX 4070 (sm_89): 112 passed, 0 failed, 34 declared skips.

## 0.0.1-alpha.129 - 2026-10-16 (Retire #[ignore] in cublas, transformer-engine, optim behind device-tests)

Workspace alpha.129 (proposed; PM allocates at gate).

- baracuda-cublas (10), baracuda-transformer-engine (10) and baracuda-optim (9) device tests move behind a per-crate `device-tests` feature, run by the self-hosted device runner. Ran on RTX 4070 (sm_89): 18 + 11 + 14 passed, 0 failed; 3 optim NCCL tests declared-skipped (UNVERIFIED).

## 0.0.1-alpha.128 - 2026-10-16 (Retire #[ignore] in kernels-bench, cuda-emit, cuda-seam behind device-tests)

Workspace alpha.128 (proposed; PM allocates at gate).

- baracuda-kernels-bench (16), baracuda-cuda-emit (10) and baracuda-cuda-seam (1) device tests move behind a per-crate `device-tests` feature, run by the self-hosted device runner; CI type-checks both feature states. Ran on RTX 4070 (sm_89): 36 + 424 + 17 passed, 0 failed.

## 0.0.1-alpha.127 - 2026-10-16 (Test: retire #[ignore] in baracuda-ozimmu; ozIMMU handle cache holds its Context)

Workspace alpha.127 (proposed; PM allocates at gate).

- baracuda-ozimmu device tests now behind device-tests (19 run on the sm_89 device runner: 0 failed).
- Fix: baracuda-cutlass's thread-local ozIMMU handle cache now holds a Context clone (same teardown hazard as the cuBLAS cache fixed in alpha.123); new tests/ozaki_backend_smoke.rs drives the Ozaki GemmPlan backend (matches CPU DGEMM; per-thread drop-order loop). The crash was NOT reproducible on the ozimmu cache before the change (0/20), so that edit is defensive.

## 0.0.1-alpha.126 - 2026-10-16 (Test: retire #[ignore] in baracuda-flashinfer; repair the flashinfer feature build)

Workspace alpha.126 (proposed; PM allocates at gate).

- baracuda-flashinfer device tests now behind device-tests (21 run with --features flashinfer,device-tests on the sm_89 device runner: 0 failed).
- Fix: the flashinfer feature did not compile at all (never built by CI): 65 undocumented FFI declarations in baracuda-kernels-sys tripped missing_docs=deny, eight baracuda-kernels attention/random modules lost their c_void/map_status imports to an unused-import sweep run without the feature (now cfg-gated), and the crate-level doctest used stale import paths.

## 0.0.1-alpha.125 - 2026-10-16 (Test: retire #[ignore] in baracuda-runtime)

Workspace alpha.125 (proposed; PM allocates at gate).

- baracuda-runtime device tests now behind the device-tests feature (59 run on the sm_89 device runner: 0 failed; 3 declared skips for exports absent on this Windows box).

## 0.0.1-alpha.124 - 2026-10-16 (CI: --locked for tools/kiss-ref-diff (SUP-001))

Workspace alpha.124 (proposed; PM allocates at gate).

- The kiss-ref-diff check now runs with --locked against a committed tools/kiss-ref-diff/Cargo.lock; each alpha bump must regenerate that lock.

## 0.0.1-alpha.123 - 2026-10-16 (Test: retire #[ignore] in baracuda-cutlass; fix cuBLAS handle cache)

Workspace alpha.123 (proposed; PM allocates at gate).

- baracuda-cutlass device tests now behind the device-tests feature (113 run on the sm_89 device runner: 0 failed).
- Fix: the thread-local cuBLAS handle cache now holds a Context clone, so cublasDestroy at thread exit no longer runs against a destroyed context (intermittent access violation, found by the first real run of these tests).

## 0.0.1-alpha.122 - 2026-10-16 (Docs: UNVERIFIED list for baracuda-kernels feature-gated tests)

Workspace alpha.122 (proposed; PM allocates at gate).

- Adds section D to docs/UNVERIFIED-HARDWARE.md (57 files / 263 tests behind features the device run does not build).

## 0.0.1-alpha.121 - 2026-10-16 (Test: retire #[ignore] in baracuda-kernels (slice 5/5))

Workspace alpha.121 (proposed; PM allocates at gate).

- Final slice behind the device-tests feature; no library code changes.

## 0.0.1-alpha.120 - 2026-10-16 (Test: retire #[ignore] in baracuda-kernels (slice 4/5))

Workspace alpha.120 (proposed; PM allocates at gate).

- Slice 4 of 5 behind the device-tests feature; no library code changes.

## 0.0.1-alpha.119 - 2026-10-16 (Test: retire #[ignore] in baracuda-kernels (slice 3/5))

Workspace alpha.119 (proposed; PM allocates at gate).

- Slice 3 of 5 behind the device-tests feature; no library code changes.

## 0.0.1-alpha.118 - 2026-10-16 (baracuda-kernels: #[ignore] retired, slice 2/5)

Workspace alpha.118 (proposed; PM allocates at gate).

- 104 more GPU test files (affine_inplace_ffi_smoke .. ) lose every `#[ignore]`, gated by the `device-tests` feature (2 files keep host-only tests with their helpers gated).
- Verified on RTX 4070 at the 5-slice head (which contains this slice's exact gating): `cargo gpu-test -p baracuda-kernels --features device-tests` 2055 passed, 0 failed, 0 skips. Files behind other cargo features are not run by that command: UNVERIFIED.

## 0.0.1-alpha.117 - 2026-10-16 (baracuda-kernels: device-tests feature; #[ignore] retired, slice 1/5)

Workspace alpha.117 (proposed; PM allocates at gate).

- New `device-tests` feature on `baracuda-kernels`; 104 GPU test files (adaptive_avg_pool2d_smoke .. fa2_varlen_smoke) lose every `#[ignore]` (file-level cfg, per-test cfg in 3 files that keep host-only tests). Tests that never carried `#[ignore]` but need a device (`select_rejects_*` and kin) are gated too: they failed a no-GPU `cargo test`.
- CI `arch-gated-check` type-checks the kernels test targets with and without `device-tests`; `device-tests.yml` runs the kernels suite on the self-hosted runner (still inert until `DEVICE_RUNNER_ENABLED`).
- Verified on RTX 4070: `cargo gpu-test -p baracuda-kernels --features device-tests` 2055 passed, 0 failed, 0 skips (default sm80+fa2). Files behind other cargo features (cudnn, fa2_backward, mamba, sm89, awq, flashinfer: 20 in this slice) are not run by that command: UNVERIFIED.

## 0.0.1-alpha.116 - 2026-10-16 (unpopped 0.20.1; contraction v1 typed declines)

Workspace alpha.116 (proposed; PM allocates at gate).

- Dependencies: `unpopped`, `unpopped-vocab`, `unpopped-cpu-c`, `unpopped-slang` and `tools/kiss-ref-diff` move to 0.20.1 (`ContractionAxes` -> `ContractionRoles`; the plan gate's `PlanError::UnservableContraction` arrives as `LowerError::InadmissiblePlan` with no baracuda code). `baracuda-cuda-emit` and `baracuda-cuda-parse` 0.20.1 (they follow the `unpopped` they work with).
- `baracuda-cuda-emit` contraction v1: the Tiny-M `assert_eq!` and float-dtype `assert!` are now typed `LowerError`s, and the emitter also declines what the 0.20 key can declare but it does not spell: accumulator other than f32 (f64 for f64), reduced-mantissa math for non-F32, a designated scale operand, and a weight dtype other than the operand dtype. One test per case plus a lowering control.
- The keyer keys every plain-F32 contraction `rm` (vendor TF32 routing policy); this SIMT kernel is a full-precision binary32 FMA chain with no input rounding. That conforms: `rm` only PERMITS reduced-mantissa rounding (KISS-CLASSIFY-6.7-0006; confirmed by the Unpopped lane), so plain F32 accepts `rm` and other dtypes decline it. A cache joining variants on the key alone treats this kernel and a TF32 vendor kernel as interchangeable; a caller needing bit-exact binary32 declares `st`. Pinned by `contraction_control_lowers_and_f32_rm_key_is_accepted`.

## 0.0.1-alpha.115 - 2026-10-16 (baracuda-driver: no more #[ignore]; device-tests feature + self-hosted runner)

Workspace alpha.115 (proposed; PM allocates at gate).

- `baracuda-driver`: 91 `#[ignore]` removed. On-device tests sit behind the new `device-tests` feature, are type-checked in CI on every PR, and are run by `cargo gpu-test` (run record `target/device-test-results.json`).
- New `device-tests.yml` (self-hosted, push main/schedule/dispatch, never fork PRs) and `device-tests-detector.yml` (red if no successful run in 7 days); both inert until `vars.DEVICE_RUNNER_ENABLED == 'true'`. `docs/DEVICE-TESTS.md`, `docs/UNVERIFIED-HARDWARE.md`.
- Verified locally on RTX 4070: `cargo gpu-test -p baracuda-driver --features device-tests` 114 passed, 0 failed, 1 declared skip.

## 0.0.1-alpha.114 - 2026-10-16 (tests: no more #[ignore]d emitter dumps, no allow(dead_code))

Workspace alpha.114 (proposed; PM allocates at gate).

- `baracuda-cuda-emit`: the 17 source-dump tests (16 in `cuda.rs`, `lift.rs::dump_lift_roundtrip`) run in a plain `cargo test`; output goes to `$VAR` if set, else `<crate>/target/baracuda-emit-dump/<test>`.
- All 37 `#[allow(dead_code)]` removed: dead items deleted, keep-alive fields renamed `_x`, cfg-only items gated by the cfg that uses them (cufile, fa2). No public API change.
- Verified: `DOCS_RS=1 cargo check --workspace --all-targets --locked`, kernels in 3 feature configs, emit 321 tests, nccl/megatron/forge/core/npp/curand tests, rustfmt.

## 0.0.1-alpha.113 - 2026-10-16 (`unpopped` family 0.18.0 -> 0.19.0) - Breaking

Workspace alpha.113 (proposed; PM allocates at gate); `baracuda-cuda-emit` and `baracuda-cuda-parse` 0.19.0 (they follow the `unpopped` 0.19.0 they work with).

- Dependencies: `unpopped`, `unpopped-vocab`, `unpopped-cpu-c`, `unpopped-slang` and `tools/kiss-ref-diff` move to 0.19.0 (KISS 0.4.3 `ctr` stage: caller-declared M/N/K/batch axes, accumulator and math fidelity; the keyer now declines malformed role hints).
- No source or golden change: baracuda has no caller of `derive_structure_key*` or `CellFacts`, so no `ContractionAxesNotDeclared` site. Emit 305 lib + integration, parse, all pass unchanged.
- Verified: sk harness (`unpopped-vocab =0.19.0`) vs KISS `026feba` `structure_key_derivation_vectors.json`, 63 vectors: ctr FAIL 15 -> 0; 47 PASS(non-prefix) + 1 PASS; 15 decline vectors give the same reason under a different name string.

## 0.0.1-alpha.112 � 2026-10-16 (sk6 adoption: `unpopped` family 0.17.3 -> 0.18.0) � Breaking

Workspace alpha.112 (proposed; PM allocates at gate); `baracuda-cuda-emit` and `baracuda-cuda-parse` 0.18.0 (they follow the `unpopped` 0.18.0 they work with).

- Dependencies: `unpopped`, `unpopped-vocab`, `unpopped-cpu-c`, `unpopped-slang` and `tools/kiss-ref-diff` move to 0.18.0 (KISS#588, conformance 0.4.0: structure key `sk5` -> `sk6`, optional `q<dtype>` on quantized `ctr` cells, Announce `list_version` 2 + `op_identity`). Breaking: every emitted structure key now starts `sk6|`.
- `baracuda-cuda-emit` goldens `contract_canonical{,_batched}_f32.cu`: line 2 only, `sk5|ctr|` -> `sk6|ctr|`; kernel bodies byte-identical. Test prefixes: `contract.rs`, `jit.rs`, `link.rs` `sk5|` -> `sk6|`.
- Announce speakers and the keyer live in `unpopped`; baracuda has none of its own, so there is nothing to regenerate here beyond the above.
- Verified: emit 305 unit + integration tests, parse, seam, cuda-vocab, kernels-types, types all pass; sk harness (`unpopped-vocab =0.18.0`) vs KISS `structure_key_derivation_vectors.json` at KISS `86196f7`: 36 vectors, 31 PASS(non-prefix), 1 PASS, 4 DECLINE-DIFFERS (3 classifier string artifacts, 1 contraction skip KISS#543), 0 FAIL.

## 0.0.1-alpha.111 � 2026-10-15 (unpopped family 0.17.1 -> 0.17.3)

Workspace alpha.111 (proposed; PM allocates at gate); `baracuda-cuda-emit` and `baracuda-cuda-parse` 0.17.3 (they follow the `unpopped` 0.17.3 they work with).

- Dependencies: `unpopped`, `unpopped-vocab`, `unpopped-cpu-c`, `unpopped-slang` and `tools/kiss-ref-diff` move to 0.17.3.
- No source or golden change: emit/parse/seam tests pass unchanged (emit 305 unit + contract 50 + jit 22 + link 2; parse 13; seam 17).

## 0.0.1-alpha.110 — 2026-10-14 (ci: CodeRipper `version-consistency` allowances)

PM-allocated (alpha.110). Config only; no source or dependency change. Merging is not a publish.

- New repo-local `.coderipper.toml` with 4 `[[allow]]` entries for `version-consistency`: `baracuda-cuda-emit` and
  `baracuda-cuda-parse` (follow the `unpopped` MAJOR.MINOR by the documented versioning exception) and
  `baracuda-examples` / `xtask` (`publish = false`, `0.0.0`). Chose `[[allow]]` over `[[tracks]]` because `tracks`
  needs a laptop-relative manifest path. CodeRipper 0.6.24: 4 un-waived High -> 4 `[waived]`.

## 0.0.1-alpha.109 — 2026-10-14 (ci: `cargo --locked`, SUP-001)

PM-allocated (alpha.109). CI only; no source or dependency change. Merging is not a publish.

- `ci.yml`: `--locked` on 20 `cargo build|check|clippy|test|doc|metadata` invocations, so CI resolves strictly from the
  committed `Cargo.lock`. Left unlocked on purpose (PM-ruled waiver): `cargo check --manifest-path
  tools/kiss-ref-diff/Cargo.toml` — its own resolution root with no committed lock, path-depending on
  `baracuda-cuda-emit`, whose version moves on every bump.

## 0.0.1-alpha.108 — 2026-10-14 (docs: C-ABI stability policy adopted, board 198)

PM-allocated (alpha.108). Documentation only. Merging is not a publish.

- `docs/planning/api-freeze/README.md`: R4 reconciled to CireSnave's 2026-10-14 ruling (quoted verbatim): from 1.0
  the C ABI does not break within a major version. §4.2 now states what that implies for the 5 809 `stable-c-abi`
  items (freeze list, additive-only, new-symbol-never-edit, deprecation through the major, `abi_version`).

## 0.0.1-alpha.107 — 2026-10-14 (sk5 adoption: `unpopped` family 0.16.0 -> 0.17.1)

PM-allocated: workspace alpha.107; `baracuda-cuda-emit` and `baracuda-cuda-parse` 0.17.1 (they follow the `unpopped` 0.17.1 they work with).
Merging is not a publish. `STRUCTURE_KEY_VERSION` 4 -> 5 (Unpopped#58, wire-visible).

- Dependencies: `unpopped`, `unpopped-vocab`, `unpopped-cpu-c`, `unpopped-slang` and `tools/kiss-ref-diff` move to 0.17.1.
  No source change was needed: baracuda only calls `structure_key`, which keeps its `op` argument.
- `baracuda-cuda-emit` goldens `contract_canonical{,_batched}_f32.cu`: line 2 only, `sk4|gem|` -> `sk5|ctr|`; the kernel
  bodies are byte-identical. Test prefixes: `contract.rs` `sk5|`, `jit.rs` `sk5|`, `link.rs` `sk5|ew2|f32|cuda:sm89|` (an add
  cell is now keyed by its derived class `ew2`, not the op family `bin`).
- Not covered: a declared contraction (`<wdt>` reads operand 1 until Unpopped's weight role lands, Unpopped#31).

## 0.0.1-alpha.106 — 2026-10-14 (ci/docs hygiene: CODEOWNERS, least-privilege permissions, glossary)

PM-tasked from the CodeRipper portfolio triage (alpha.106 allocated by the PM). Merging is not a publish. No behaviour change.

- `.github/CODEOWNERS`: `* @ciresnave` (WSP-001).
- Workflows (SUP-008): `ci.yml` gets top-level `permissions: contents: read`; the two liveness workflows move
  `issues: write` from workflow level to their single job. Every action was already pinned to a full SHA.
- `GLOSSARY.md`: the project's domain terms, defined once (DOC-009).

## 0.0.1-alpha.105 — 2026-10-14 (docs: provenance audit method note)

PM-tasked (alpha.105 allocated by the PM). Merging is not a publish. Documentation only.

- `docs/provenance/METHOD.md`: one-page reusable method (index enumeration, origin tracing, blob-id verification,
  pins, verbatim-licence rule, what to record, three-bucket PR shipping with proofs) for the fuel / lightbulb /
  mlmf lanes. `PROVENANCE.md` links it.

## 0.0.1-alpha.104 — 2026-10-14 (docs: provenance — upstream reference commits recorded)

PM-tasked (alpha.104 allocated by the PM). Merging is not a publish. Documentation only.

- `VENDOR.md` / README of bitsandbytes, causal-conv1d, mamba, xformers, apex, transformer-engine, fuel-q8_1
  and flash-attention now record an upstream reference commit (date-bounded where the vendor-time commit was
  never recorded; stated as such), and the fuel-q8_1 Fuel -> candle -> llama.cpp / xinfer chain by blob equality.

## 0.0.1-alpha.103 — 2026-10-14 (docs: provenance — header-comment corrections)

PM-tasked (alpha.103 allocated by the PM). Merging is not a publish. **Comment-only edits to 32 code files:
after stripping comments and whitespace every one is identical to its previous blob
(`docs/provenance/header-comment-changes-verified.tsv`).**

- cast/fill/affine: the unsupported "Eric Holscher" holder replaced by the true origin (candle contributors via
  Fuel; upstream names no holder). attention.rs licence label corrected to MIT. Apex rewrites: invented NVIDIA
  copyright line replaced by an origin note. SPDX/origin added to sort, cutf-derived headers, CUDA-L2 probes.
- `baracuda-forge`: `NOTICE` restated with measured per-file differences (four "verbatim" claims did not hold);
  `// Origin:` line on each module.

## 0.0.1-alpha.102 — 2026-10-14 (docs: provenance — licence texts carried verbatim)

PM-tasked (alpha.102 allocated by the PM). Merging is not a publish. **Licence/attribution files only: no
.cu/.cuh/.h/.rs byte changed.**

- Added verbatim upstream licence texts: candle (MIT + Apache-2.0), llama.cpp, Ootomo cutf, CUDA-L2,
  Maratyszcza/FP16, bitsandbytes `NOTICE.md`; `docs/provenance/licence-files-verified.tsv` proves blob equality.
- Replaced non-verbatim `LICENSE` (bitsandbytes, causal-conv1d, mamba, xformers, apex), `AUTHORS`
  (causal-conv1d, mamba) and TE `ATTRIBUTION.md`'s embedded Apache text with upstream bytes.
- Baracuda-written AUTHORS files now say so on their first line.

## 0.0.1-alpha.101 — 2026-10-14 (docs: third-party provenance audit — `PROVENANCE.md`)

PM-tasked (alpha.101 allocated by the PM). Merging is not a publish. No code change; no vendored file,
licence file or source header touched.

- New `PROVENANCE.md` + `docs/provenance/*.tsv`: every vendored/derived file traced to origin and
  compared against upstream; gap register G-* and the proposed fixes that need a PM decision.
- Corrected baracuda-authored docs only: FlashInfer tag/commit, FA2 modified-file list + candle pin,
  AWQ launcher path, mHC and Apex header claims, `LICENSE-thirdparty.md` (q8_1 family now ships;
  unresolvable llama.cpp commit id).

## 0.0.1-alpha.100 — 2026-10-14 (docs: API-freeze — Fuel `*Descriptor` exposure measured; census-per-release process)

PM-tasked (alpha.100 allocated by the PM; docs are not exempt). Merging is not a publish. No code change.

- `docs/planning/api-freeze/README.md` §7.1: Fuel `e6cbf782` references 0 of the 257 kernels `*Descriptor`
  structs (positive control included); §7.2: census re-run per release. Section order fixed (7, 8).
- ROADMAP: slices (c)/(d) recorded.

## 0.0.1-alpha.99 — 2026-10-14 (docs: API-freeze slice 2 — family denominators + R2 worklist)

PM-tasked (alpha.99 provisional, PM allocates at gate). Merging is not a publish. No code change.

- `docs/planning/api-freeze/`: `kernels-families.tsv` (R6 denominator), `r2-worklist.tsv` (792 pub-field
  structs lacking `#[non_exhaustive]`, split Descriptor / Args / other), README section 8, `tool/slice2.py.txt`.

## 0.0.1-alpha.98 — 2026-10-14 (docs: `Element` vs `DeviceRepr + Copy` layering note)

PM-tasked (R1 of the API-freeze review; alpha.98 provisional, PM allocates at gate). Merging is not a publish.
No behavioural change.

- `ARCHITECTURE.md`: new "Trait layering" section; corrected the sub-trait list (`IntElement` / `FpElement` /
  `BinElement` are `KernelDtype` markers, not `Element` sub-traits).
- `baracuda-kernels-types` crate docs: why the two bounds coexist and that unifying is Unpopped's.

## 0.0.1-alpha.97 — 2026-10-14 (docs: API-freeze inventory, classification, breaking-change policy — slice 1)

PM-tasked. Merging is not a publish. No code change.

- New `docs/planning/api-freeze/`: a `syn`-based census of every `pub` surface from `git ls-files`
  (20 076 items / 74 library crates; supersedes the line-grep first pass), a mechanical
  stable / C-ABI / vendor-mirror / `doc(hidden)` / candidate-for-removal classification, the
  *proposed* (not adopted) breaking-change policy including the C ABI, and the `Element` vs
  `DeviceRepr + Copy` recommendation (keep the split, document it; unifying is Unpopped's).
- Enumerator + classifier source shipped as `tool/*.txt` for reproduction.
- No `0.1.0-beta.0` cut; nothing hidden, narrowed or removed.

## 0.0.1-alpha.96 — 2026-10-14 (CI: third-party Actions pinned to full commit SHAs)

PM-tasked (alpha.96 allocated by the PM). Merging is not a publish. No code change.

- `.github/workflows/{ci,cuda-vocab-pin-liveness,pytorch-baseline-liveness}.yml`: 11 `uses:`
  lines moved from mutable refs (`@v4`, `@v2`, `@stable`, `@1.85.0`) to 40-hex commit SHAs
  with the tag in a trailing comment (checkout v7.0.1, rust-cache v2.9.2, rust-toolchain).

## 0.0.1-alpha.95 — 2026-10-14 (docs: ROADMAP refresh + API-freeze pub-surface inventory)

PM-tasked (alpha.95 allocated by the PM; docs are not exempt from the version rule).
Merging is not a publish. No code change.

- `ROADMAP.md`: header corrected (`main` was stated as alpha.85); the Linalg bench is
  no longer called the "next tranche" (`benches/linalg.rs` exists; the open part is the
  `BENCHMARKS.md` rollup, which needs a quiet-box run); a dated wait for
  `baracuda-cuda-seam` publishability, blocked on fuel's board #106 Step A.
- NEW `docs/planning/api-freeze-pub-surface-audit.md`: public-surface inventory and the
  `Element` vs `DeviceRepr + Copy` split resolved by reading (Unpopped-owned sealed subtrait).

## 0.0.1-alpha.94 — 2026-10-12 (Fuel seam moves out of baracuda-cuda-emit — **Breaking** for `cuda-emit/seam`)

PM-tasked (alpha.94 and cuda-emit 0.16.1 allocated by the PM). Merging is not a
publish.

- **BREAKING — `baracuda-cuda-emit 0.16.1`: the `seam` feature and
  `baracuda_cuda_emit::seam` / `baracuda_cuda_emit::BaracudaSynthesizer` are
  removed.** They moved, unchanged, to the new `baracuda-cuda-seam` crate
  (`baracuda_cuda_seam::BaracudaSynthesizer`; its `nvrtc` feature forwards to
  cuda-emit's). Why: `cargo publish` of cuda-emit 0.16.0 failed with
  "dependency `fuel-kernel-seam` does not specify a version" — crates.io rejects
  any git dependency, optional or not, and board #106 Step A
  (`JitRequest::target: TargetId`, used by `BaracudaSynthesizer`) exists only on
  fuel `main` (c02da348); the registry's latest `fuel-kernel-seam` is 0.11.2 with
  `arch: ArchSku` only. With the two git lines out of its manifest cuda-emit
  publishes again; crates.io has it only at 0.14.3.
- **Consumer: `fuel-dispatch`** (fuel `origin/main`,
  `fuel-dispatch/Cargo.toml:70`, feature `jit-synth`, plus
  `tests/jit_synth_kernel_live.rs`) depends on `baracuda-cuda-emit` with
  `features = ["seam", "nvrtc"]`. It pins cuda-emit `0.11.0`, so nothing breaks
  until fuel follows to `>= 0.16.1`; then it must depend on `baracuda-cuda-seam`
  instead. `baracuda-cuda-seam` is `publish = false` until fuel publishes its
  Step-A seam crates (no date), so fuel can only reach it by path/git until then.
- **New crate `baracuda-cuda-seam`** (`publish = false`, lockstep `alpha.94`):
  `seam.rs` and both `fuel-kernel-seam{,-types}` git pins (rev `c02da348`). CI's
  three seam legs retarget from `-p baracuda-cuda-emit --features seam` to
  `-p baracuda-cuda-seam`; it is also in the driver-free `cargo doc` list.
- cuda-emit: dropped the `seam` feature; `convert` and `nvrtc` unchanged.

## 0.0.1-alpha.93 — 2026-10-12 (baracuda-types `bytemuck` feature now does something)

PM-tasked (alpha.93 allocated by the PM). Merging is not a publish.

- **`baracuda-types` `bytemuck` feature:** the feature (and its README row,
  "`Pod` / `Zeroable` for the scalar types") existed but nothing in the crate used
  the dependency. It now provides `bytemuck::Zeroable` + `bytemuck::Pod` for
  `Half`, `BFloat16`, `Complex32` and `Complex64` (hand-written, so no
  `bytemuck/derive`; layouts are `repr(transparent)` over `u16` / `repr(C)` over
  two equal-width floats, no padding). Enables `bytemuck::cast_slice` between
  these types and `u8` / `f32` / `f64`. Additive; default features unchanged.

## 0.0.1-alpha.92 — 2026-10-12 (transmute_copy size guard + misaligned test cast)

PM-tasked; alpha.92 allocated by the PM. Merging is not a publish.

- **`baracuda-kernels` `AffinePlan::select` / `FillPlan::select`** refuse a `T`
  whose `size_of::<T>()` disagrees with the width of `T::KIND`
  (`Error::Unsupported`). `run` reads `desc.a` / `desc.b` / `desc.value` with
  `transmute_copy::<T, f32|f64|i32|i64|f16|bf16>` on the strength of the `KIND`
  match alone; a width mismatch would read past (or short of) the scalar. Unit
  tests pin the width table (`kind_size_matches`).
- **`tests/inplace_aliasing_extended_smoke.rs`:** the f32→i32 in-place readback
  cast a `Vec<u8>` pointer to `*mut f32` (a misaligned `&mut [f32]`); it now
  downloads into a `Vec<f32>` and takes `to_bits()`. All 7 on-device tests pass
  on the RTX 4070 (`--ignored`, under `gpu-run`).
- **`scripts/check-device-run-invocations.sh`:** reads each markdown file directly
  (`done < "$f"`) instead of through `body=$(cat "$f")` / `<<< "$body"`. The
  here-string hangs on MSYS/Git bash once a file passes ~64 KB (this entry pushed
  `CHANGELOG.md` over it and hung the Windows job); the rules are unchanged.

## 0.0.1-alpha.91 — 2026-10-12 (unpopped 0.16.0 follower bump)

PM-tasked follower (alpha.91 allocated by the PM). Merging is not a publish;
alpha.89 / alpha.90 stay unpublished.

- **`unpopped` family `0.15.0 -> 0.16.0`** (`unpopped`, `unpopped-vocab`,
  `unpopped-cpu-c`, `unpopped-slang`). `baracuda-cuda-emit` / `baracuda-cuda-parse`
  `0.15.0 -> 0.16.0` (MAJOR.MINOR follow unpopped; versioning exception above).
- **CpuC now lowers `f16` / `bf16`** (through an `unsigned short` carrier and
  integer helpers). `backend_declines.rs` asserted the old typed
  `UnsupportedDtype` decline; it is now
  `cpuc_emits_halves_and_f32_and_declines_vectorized_schedule`: the halves emit a
  host loop at a scalar-schedule key, a vector-aligned key is a typed
  `UnsupportedSchedule` decline (v1 serves only the scalar contiguous path), and
  f32 is the positive control.
- **KISS `cuda:` seed re-vendored at `5b28bf51`** (was `becf90fc`). The seed now
  carries two blocks: the 13-row token set (every `cuda:` token the maintainer
  supports, NVRTC-only ones included) and the 4-row dispatch set.
  `kiss-cuda-seed.tsv` holds both; `semantic_agreement_with_the_pinned_kiss_seed`
  compares manifest members to the dispatch set as before and additionally
  asserts every dispatch token is in the token set (KISS's own rule). The
  `cuda-vocab-pin-liveness` workflow now extracts tokens from both blocks (its
  old `,/^```$/p` slice stopped at the first fence and would have read an empty
  main set). **Open, not decided here:** the manifest still lists the 4 dispatch
  members, not the 13-token set; widening it is a `vocabulary_version` decision.
- Absorbed with no source change: `half_load_intrinsic` / `half_store_intrinsic`
  removal (`cfamily_shadow.rs` carries frozen local copies),
  `scalar_ctype(F16|Bf16) = "unsigned short"` (the shadow's own table),
  FP8 `Cmp*` U8 masks, kiss-ref 0.4.0 `non_exhaustive`, and the `__expf` refusal
  pin in `baracuda-cuda-parse/tests/convert.rs` (still green).

## 0.0.1-alpha.90 — 2026-10-11 (unpopped 0.15.0 / kiss-ref 0.4.0 follower bump)

PM-tasked KISS follower. Lockstep bump to `0.0.1-alpha.90`; merging is not a
publish (alpha.89 publish is deferred until this lands).

- **`unpopped` family `0.14.3 -> 0.15.0`** (`unpopped`, `unpopped-vocab`,
  `unpopped-cpu-c`, `unpopped-slang`). Breaking upstream: `__expf` / `__logf` no
  longer lift to the exact `Exp` / `Log`; they are `LiftError::Unrecognized`
  (`expf` / `logf` unchanged). `baracuda-cuda-parse/tests/convert.rs` pinned the old
  mapping: `cuda_lifts_unary_intrinsic` now uses `expf`, and a new
  `cuda_fast_math_intrinsics_refuse_not_lift` asserts both fast-math spellers refuse.
- **`baracuda-cuda-emit` / `baracuda-cuda-parse` `0.14.4 -> 0.15.0`** — MAJOR.MINOR
  follow the `unpopped` release they build against (versioning exception above).
- **`tools/kiss-ref-diff`: `kiss-ref-core` / `kiss-ops-vocab` / `kiss-classify-vocab`
  `0.3.4 -> 0.4.0`**, `unpopped` / `unpopped-vocab` `0.15.0`. The tool (its own
  `[workspace]`, not a member) type-checks against them.

## 0.0.1-alpha.89 — 2026-10-11 (lockstep bump for board #162 bench run/report guide)

`#161` docs(bench): `bench-reports/` location decision (tracked directory, reports
untrusted), `docs/guides/kernel-bench-reports.md` run/report guide and the
noisy-vs-quiet protocol. Docs only. Lockstep bump to `0.0.1-alpha.89` (every
lockstep crate; `baracuda-cuda-emit` / `baracuda-cuda-parse` stay `0.14.4`).
Merging this bump is not a publish.

## 0.0.1-alpha.88 — 2026-10-11 (lockstep bump after board #162 bench slices 1/2a/2b and the docs/emit chores)

`main` carried several merged changes at the `alpha.87` string with no version
change of their own. Per CireSnave's rule that a pushed change changes the
version, the lockstep family moves to `alpha.88`, which retroactively covers:

- `#145` docs(vendor): corrected `fuel-q8_1` provenance (llama.cpp + xinfer, both MIT).
- `#146` docs: llama.cpp/ggml CUDA technique catalogue (Phase A).
- `#148` docs: sm_61-through-latest is in scope (CireSnave ruling) + parse/emit gap list.
- `#154` chore(cuda-emit): shadow 4 CUDA scalar spellers out of `unpopped::cfamily`.
- `#156` docs(design): board #162 kernel perf baseline + cross-machine report design.
- `#157` feat(bench): board #162 slice 1 — timing stats, machine-state, baseline key.
- `#158` feat(bench): board #162 slice 2a — `BenchReport` schema + validation.
- `#159` feat(bench): board #162 slice 2b — `baracuda-bench run --report`.

Lockstep bump to `0.0.1-alpha.88` (every lockstep crate; `baracuda-cuda-emit`
/ `baracuda-cuda-parse` stay on their `unpopped`-matched line, unaffected).
Merging this bump is not a publish.

## 0.0.1-alpha.86 — 2026-10-06 (registry-build fix: baracuda-ozimmu-sys's hardcoded sibling path)

`baracuda-ozimmu-sys/build.rs` resolved `baracuda-kernels-sys`'s CUDA header
directory via `CARGO_MANIFEST_DIR.parent().join("baracuda-kernels-sys/kernels/include")`
— a filesystem-sibling path that only exists in the monorepo. Published
crates' publish-verify build (and any real consumer installing from
crates.io) panicked, since the registry doesn't lay dependencies out as
literal sibling directories. Blocked `baracuda-ozimmu-sys` and everything
depending on it: `baracuda-ozimmu`, `baracuda-cutlass`, `baracuda-kernels`,
`baracuda-flashinfer`, `baracuda-flashinfer-sys`.

Fix: `baracuda-kernels-sys` now exports its header directory through Cargo's
own `links = "baracuda_kernels"` mechanism (`cargo:include=<absolute path>`,
emitted before either of its own early-returns so it's set even under
`DOCS_RS=1` or with no arch feature active). `baracuda-ozimmu-sys` reads the
resulting `DEP_BARACUDA_KERNELS_INCLUDE` env var instead. This required
declaring `baracuda-kernels-sys` as a real `[dependencies]` edge (not
`[build-dependencies]`) on `baracuda-ozimmu-sys` — empirically confirmed a
`[build-dependencies]`-only edge does NOT trigger Cargo's `DEP_*`
propagation to the dependent's own build script, `default-features = false`
to avoid forcing kernels-sys's default `sm80` forge onto every consumer
that only wants the header.

Verified: a positive-controlled `git grep -n '\.parent()'` across every
`crates/*/build.rs` found exactly this one hardcoded-sibling-path instance
workspace-wide (none of the other 5 affected crates have their own
`build.rs` at all — they only failed transitively). Reproduced the failure
directly (not assumed) against the `[build-dependencies]`-only edge three
times in fresh, isolated target directories; confirmed the fix with a real
build of `baracuda-ozimmu-sys` (22m12s, the actual CUDA compile, not a
type-check) and `baracuda-ozimmu` (13m08s). `baracuda-cutlass` /
`baracuda-kernels` / `baracuda-flashinfer` / `baracuda-flashinfer-sys` were
NOT separately isolated-build-verified in this round — their own `ozimmu`
forwarding feature is opt-in (not default), and this session's build
contention (self-inflicted: too many concurrent fresh-target-directory
attempts while diagnosing the root cause) made further multi-crate CUTLASS
forges impractical to run safely; they inherit the same fix mechanically
(no build.rs of their own), but the PM's own full republish-verify pass is
the first REAL confirmation for those four.

Lockstep bump to `0.0.1-alpha.86` (every lockstep crate; `baracuda-cuda-emit`
/ `baracuda-cuda-parse` stay on `0.14.3`, unaffected — this fix doesn't touch
either).

## 0.0.1-alpha.85 — 2026-10-03 (version-ambiguity fix: lockstep bump after #147/#151)

`#149` set the lockstep family to `alpha.84`, but `#147` (the K-quant row
off-by-one + batched MMVQ width-decline fix, `baracuda-kernels-sys` /
`baracuda-kernels-bench`) and `#151` (board #106 Step B,
`NvrtcCompiler::new(TargetId)`, touching `baracuda-kernels-bench`'s test
callers) both merged to `main` AFTER that bump, with no accompanying version
change. The already-published 46-crate `alpha.84` batch on crates.io does
**not** carry either fix, while `main`'s source does — the same version
string would otherwise name two different code states. Per CireSnave's
one-version-per-project rule, the whole lockstep family (70 crates; the
`baracuda-cuda-emit` / `baracuda-cuda-parse` exception line stays at
`0.14.3`, unaffected) moves to `alpha.85` before any further publishing.

Pure version-string bump — no kernel/code changes in this commit. Every
`crates/*/Cargo.toml` `version` field, the root `Cargo.toml`'s matching 70
dependency pins, and `Cargo.lock`'s matching entries move from
`0.0.1-alpha.84` to `0.0.1-alpha.85`, hand-edited (not an unlocked `cargo
update`) and verified self-consistent with `cargo metadata --locked` /
`cargo check --locked` (zero resolver side effects).

## 0.0.1-alpha.84 — 2026-10-03 (unpopped-vocab family unification; sm_61-through-latest groundwork)

Per CireSnave's ruling that baracuda will support sm_61 through the latest
architecture via Unpopped's CUDA parse/emit pipeline (board #106), the
workspace moves off a stale `unpopped-vocab 0.11.0` pin and onto the current
`unpopped`/`unpopped-vocab`/`unpopped-cpu-c`/`unpopped-slang 0.14.3` line
(#149). Bumping `unpopped-vocab` alone would have put two semver-incompatible
copies of it in `baracuda-cuda-emit`'s dependency graph (one direct, one
transitive through `unpopped 0.11.0`); the whole family moves together.

**`baracuda-cuda-emit` 0.11.1 → 0.14.3** (the `unpopped`-tracking exception
line: its MAJOR.MINOR now matches the `unpopped` it builds against).

**`baracuda-kernels-types` carries a visible dependency change even though its
own public surface is purely additive.** It re-exports `unpopped_vocab::*`
wholesale; diffed byte-for-byte against the 0.11.0 and 0.14.3 published
tarballs: 5 new names (`DeriveDecline`, `dtype_numeric_kind`,
`dtype_storage_bits`, `try_structure_key`, `try_structure_key_token`), nothing
removed or renamed. Fuel, which consumes this re-export, sees only additions.

**Fixed four of baracuda's own `cuda.rs` gates that were reading
unpopped-vocab 0.14.0's structure-key semantics change incorrectly** (that
change itself landed cleanly in #148/the Unpopped#36 review — this is
baracuda's own code catching up, not a defect in Unpopped). unpopped-vocab
0.14.0 made the broadcast mask frame-coordinate and right-aligned
(KISS-Classify §6.5-0014 as amended by KISS#519): a lower-rank operand's
"this frame axis is absent" padding bit now shares bit positions with a real
own-axis stride-0 broadcast bit. The reduction general-path and im2col gates
read that mask by raw axis index, conflating the two, so a reduction/im2col
output that legitimately collapses rank (the entire point of those ops)
started reading as spuriously aliased. Switched both to
`out_key.contig == Contiguity::Broadcast`, which is driven by the operand's
own-axis-only `own_bcast` and is blind to frame padding by construction.

Two test fixes alongside the gate fix, both verified against Unpopped's own
re-derivation: a stale test pinning a now-resolved 0.11-era classification
ambiguity (renamed, expectation reversed to the new, more precise
classification), and one real correctness finding — a test that paired a
`RowReduce` op (which writes one value per input element) with a collapsed
output key, a genuine out-of-bounds-write shape that the test never caught
because it only grepped emitted source text and never ran the kernel.
Unpopped's own plan-validation gate correctly started rejecting it under
0.14.0; the fix was the test's key shape, not the gate.

70 crates move to `0.0.1-alpha.84`. `baracuda-cuda-emit` moves independently
to `0.14.3` on the `unpopped`-tracking exception line; `baracuda-cuda-parse`
stayed at `0.11.0` in #149 (flagged, not fixed there — the same question
`baracuda-cuda-emit` just answered).

**Follow-up, same day**: `baracuda-cuda-parse` — the other crate on the
exception line, same `unpopped`/`unpopped-vocab` dependency — moves to
`0.14.3` too, for the identical reason. Also corrected a stale README claim
that this crate was unpublished (`publish = false`); it has carried no such
field since it was published to crates.io on 2026-09-26, and the README
paragraph describing the exception line hadn't been updated since. The
"70 publishable crates" status line is corrected to the real, grepped count:
72 crates total, 71 publishable, 1 non-publishable (`baracuda-kernels-bench`).

**Publishing to crates.io in two phases (2026-10-03).** Phase 1 publishes 8
crates at `alpha.84`: `baracuda-types-derive`, `baracuda-core`,
`baracuda-cuda-sys`, `baracuda-types`, `baracuda-driver`,
`baracuda-kernels-types`, `baracuda-cuda-vocab`, `baracuda-cuda-emit`, plus
`baracuda-cuda-parse` (joins once this PR merges). Phase 2, during a
scheduled quiet window, publishes the remaining ~63 crates (including the 7
CUTLASS-forging ones). Until Phase 2 completes, those crates stay at their
previous published version on crates.io even though the source tree here is
uniformly at `alpha.84` — `0.0.1-alpha.82` remains the last version actually
live on the registry for most of the family until that run happens.

## 0.0.1-alpha.83 — 2026-09-27 (MMVQ launcher-side width decline)

Closes the direct-`-sys`-caller half of #128 (#139): the type-0/1 GGUF MMVQ
launchers (`launch_type01_mmvq`/`launch_type01_mmvq_strided` in
`baracuda-kernels-sys/kernels/gguf/mmvq.cu`) now decline `ncols % 64 != 0`
themselves, mirroring the Rust plan layer's existing `#127` decline
(`GgufMmvqPlan`), so a caller using this crate's raw `extern "C"` launchers
directly can no longer trigger the cross-row over-read that decline exists to
prevent. Verified with a numeric measurement, not just compute-sanitizer
memcheck: the pre-fix contamination (invisible to memcheck since it stays
inside the allocation for every row but the last) was reproduced and measured
bit-exact against a hand-derived prediction before being confirmed fixed.

Two related findings filed as follow-up issues, not fixed here: #140 (a
`row > nrows` off-by-one in the K-quant templates, latent only because
`GGML_CUDA_MMV_Y = 1` masks it) and #141 (the batched MMVQ path has the same
raw-caller exposure).

70 crates move to `0.0.1-alpha.83`. `baracuda-cuda-emit` and
`baracuda-cuda-parse` stay on the `unpopped`-tracking exception line.

**Not yet published to crates.io as of this entry** — the version is
allocated on `main` at gate time; `0.0.1-alpha.82` remains the last version
actually live on the registry until the publish runs.

## 0.0.1-alpha.82 — 2026-09-25 (baracuda-cuda-parse, CUDA parse-side donation)

Adds `baracuda-cuda-parse` (#133): the parse-side (`.cu` -> IR) half of the
CUDA donation to Unpopped's neutral core, mirroring `baracuda-cuda-emit`'s
emit-side placement. Unpublished (`publish = false`). Wired into the
driver-free CI job (build, clippy, clippy `--tests`, test, doc).

70 crates move to `0.0.1-alpha.82`. `baracuda-cuda-emit` and
`baracuda-cuda-parse` stay on the `unpopped`-tracking exception line at
`0.11.0`.

## 0.0.1-alpha.81 — 2026-09-17 (MMVQ width decline, narrow-float bit moves, unpopped 0.11, licence text)

The 107 commits after the published alpha.79 tree (`16621ddb`). 70 crates are
published: 69 at `0.0.1-alpha.81`, plus `baracuda-cuda-emit 0.11.0`.
`baracuda-cuda-vocab` is published for the first time.

`0.0.1-alpha.80` was tagged (`264882e1`) but never published: its
`baracuda-cuda-vocab` lacked the licence files every other crate carries.
alpha.81 is the same release with those files added and a guard against a
repeat.

### Fixed

- **Licence text ships in every published crate.** The workspace licence is
  `MIT OR Apache-2.0`, but alpha.79's published crates carried no licence
  files: the per-crate `LICENSE-MIT` / `LICENSE-APACHE` copies were added
  after it (#18). `baracuda-cuda-vocab` now has them too.
  `scripts/check-crate-licences.py` fails when a publishable crate lacks
  either file or holds a copy that differs from the root. It runs in CI, and
  `scripts/publish.ps1` refuses to publish when it fails.
- **GGUF MMVQ over-read (#127).** The type-0/1 MMVQ kernel (Q4_0, Q4_1, Q5_0,
  Q5_1, Q8_0) reads whole 64-column strides. `GgufMmvqPlan` and
  `GgufMmvqBatchedPlan` only required a multiple of 32, so at
  `ncols % 64 == 32` they read 32 columns past `ncols`. Under compute-sanitizer
  memcheck on an RTX 4070, Q8_0 2×32 gave 41 errors; 2×64 gives 0. Both plans
  now return `InvalidProblem` for those widths, in release builds too.
  `GgufMmvqMultiMPlan` is unaffected. Direct `baracuda-kernels-sys` callers are
  still exposed; see #128.
- **Narrow-float min/max moves the operand's bits** (KISS #355/#416,
  §6.16-0009). This covers reductions, cumulative min/max, pooling, and
  min/max/neg/abs/copysign inside the element or the epilogue. A moved f16/bf16
  NaN is no longer quieted (#67, #70, #72, #73, #75).
- **Flash SDPA and flash sm_89** decline an over-cap shared-memory request with
  a typed error instead of an opaque status 1001, and one bad shape no longer
  hides the rest (#76, #78, #82).
- **sm_89 `int4_gemm`** compile break (#55). The `BiasElementKind` import is
  now gated to sm89 (#59).
- **cuda-emit** owns the `Rsqrt` intrinsic spelling (#46).
- **Tools:** `kiss-ref-diff` compiles again, and CI now type-checks it (#125).
  The benchmark rollup aggregates runs instead of publishing an arbitrary one
  (#92), and it refuses a regen that would drop op families (#79).

### Added

- **`baracuda-cuda-vocab`:** the owner source for the `cuda:` KISS §6.8
  namespace. It includes the §6.8-0008 manifest generator, a freshness gate,
  and a semantic-agreement gate against KISS's pinned seed (#39–#43).
- **cuda-emit:** the §6.16-0009 bit-move route for `RowReduce` (#110) and
  `Select` (#118).
- **cutlass:** the build fails if a tile exceeds sm_89's shared-memory cap
  (#87, #121).
- **§6.8-0004 reachability guard**, plus a fix for the seam-reachable panic it
  found (#34).
- **Benchmarks:** loss ops against PyTorch in f32/f16/bf16 (#63, #69); Linalg
  tranche 1, cholesky and lu (#89); dispersion reported beside every median,
  including the PyTorch column (#91, #94); frozen PyTorch baseline provenance
  (#54, #61, #62); liveness checks on every self-bench (#56, #58).

### Changed

- **Dependencies:** adopted `unpopped` / `unpopped-vocab` / `unpopped-cpu-c` /
  `unpopped-slang` 0.11.0 (from `unpopped` 0.1.0 at alpha.79). This includes the
  `VariantFidelity` rename and the `Result<Spelling>` lowering seams (#18, #24,
  #33, #65, #85, #101, #123). Also newest compatible versions and `thiserror 2`
  (#47).
- **Build:** forge nvcc parallelism is capped at 4 by default through the
  workspace `[env]` (#53).
- **CI:** Rust toolchain pinned to 1.98.0, with the MSRV (1.85) scoped to the
  crates a job actually builds (#29). Also: intra-doc links denied (#28),
  test-crate locality (#27), the CUDA-free feature-gated surface (#31),
  `DOCS_RS` type-checks of the arch-gated library and bench tests (#55, #124),
  and LF line endings enforced (#30).

## 0.0.1-alpha.79 — 2026-08-15 (the Unpopped carve; contraction layouts)

*Backfilled on 2026-09-17 from commit history (`449583e6..16621ddb`, 53
commits). The published crate was built from `16621ddb`, which the retained
`release/v0.0.1-alpha.79` branch preserves.*

### Changed

- **The kernel generator moved out into the standalone, vendor-neutral
  [`unpopped`](https://crates.io/crates/unpopped) / `unpopped-vocab` crates.**
  Baracuda now consumes them from crates.io. `baracuda-kernelgen` was retired,
  and the CUDA emitter, NVRTC JIT and seam `Synthesizer` now live in the new
  `baracuda-cuda-emit`.
- `DeviceRepr` is owned by the kernel vocab and re-exported by
  `baracuda-types`.

### Added

- **Contraction layouts:** `LayoutOrder` plus lhs/rhs order on
  `ContractionKey`. `classify_mat_layout` derives packed transposes and admits
  broadcast (stride-0) axes for GQA KV. Permute views are allowed on
  contraction operands. Stride binding uses extent products, and the oracle
  reads operand layout by physical strides.
- **`require!`:** a declare-and-report primitive for on-device tests.

### Fixed

- **aarch64 Linux:** `cuDeviceGetLuid` takes a `c_char` buffer (#15).
- **forge:** honours `NUM_JOBS` as a cap and surfaces fatal `ptxas` errors.
- **vocab:** declines batch-inner packed contraction layouts.

## 0.0.1-alpha.78 — 2026-07-31 (IR-hub frontends, shape oracle, sk3, attention weights)

*Backfilled on 2026-09-17 from commit history (`38f156c5..449583e6`, 173
commits).*

### Added

- **Flash decoding:** optional per-key attention weights `a[B,H,Sk]` for
  H2O/R-KV eviction, and an optional head-mean output `a_mean[B,Sk]`.
- **FA2:** backward compilation is split behind the opt-in `fa2_backward`
  feature, so the default `fa2` build is forward-only.
- **Reductions:** S8/U8 support (wrapping store, integer predicates, and exact
  counts past 2^24).
- **Shapes:** the KISS-Ops §6.20 shape-expression vocabulary, evaluator and
  canonical byte codec, plus an output-shape oracle for every access pattern.
- **Contraction:** fused matmul with a per-column bias/activation epilogue, a
  batched `[B,M,K]·[B,K,N]` form, and a CPU numeric reference.
- **Contracts:** recipe-carrying contracts for non-elementwise ops (gather,
  scatter, RowReduce, reduction, scan), a KISC-framed bundle emitter, and the
  seam Announce read side.
- **kernelgen** (now `unpopped`): an IR→Slang backend, a portable-C backend,
  tree-sitter CUDA/Slang converter frontends with `lift`, a CPU oracle,
  precision-first (`MorePrecise`) variants, a human-readable IR text form, and
  generated freestanding helpers.
- **Decode:** capture-safe dense m=1 GEMV and `gather_rows`.
- **driver:** cross-framework `from_raw` / `borrow_raw` on `Context`,
  `Stream`, `Event` and `Device`.

### Changed (breaking)

- **`structure_key` sk2 → sk3:** the GEM precision coordinates (KISS sk3 RFC).
- **`SEAM_MAGIC`** is now `0x4D414553` (LE bytes `"SEAM"`), changed in lockstep
  with Fuel.
- **Recipes:** `Rem` → `rem_floor`, `Round` → `round_even`, and
  `reduce_extent` → `reduced_count`.

### Fixed

- NaN-propagating elementwise Max/Min emit `max_prop` / `min_prop`, which keep
  A on numeric ties.
- Zero-stride window/im2col geometry and `i64::MIN / -1` are now declined
  instead of dividing or panicking.
- The structure-key work class is the frame maximum across operands.

## 0.0.1-alpha.77 — 2026-07-09 (post-ramp codegen breadth + the CapturedRun `_doff` unblock)

Ten adversarially-reviewed increments on top of alpha.76: a device-resident
dynamic range-start WriteSlice that unblocks Fuel's `CapturedRun` (CUDA-graph
decode replay), and nine `baracuda-kernelgen` expressibility/performance
increments closing the last named codegen gaps (rope, triu, fused dropout,
fused argsort, top-k, im2col, f64 params) and adding measured cooperative
variants (block-scan, partial-select top-k). Each shipped through the standing
discipline: design-scout → background implementation → adversarial multi-lens
review (find + refute-verify) → on-device validation on an RTX 4070 (sm_89).
`baracuda-kernels-types` is UNTOUCHED (no `STRUCTURE_KEY_VERSION` bump) — every
increment keys additively.

### Added

- **`_doff` WriteSlice** (`baracuda-kernels-sys`, form B): a device-resident
  dynamic range-start variant of the bespoke `write_slice` so a captured KV
  decode write survives CUDA-graph replay (capture bakes launch-arg values; the
  offset now rides a fixed-address device cell updated by H2D memcpy). Unblocks
  Fuel's `CapturedRun`. ABI frozen with the Fuel JIT-seam session.
- **kernelgen — BASE_OFFSET slice**: runtime per-operand base element offsets
  (`long long off{i}` launch args); **rope closed BIT-EXACT** vs the bespoke.
- **kernelgen — WHERE/SELECT**: `ScalarExpr::Select` (the IR's first 3-child
  node); bit-identical triu closes the increment-0d signed-zero gap.
- **kernelgen — HETERO MULTI-OUTPUT**: per-output dtypes
  (`OpDef.extra_out_dtypes`); the first mixed-dtype multi-output kernel — fused
  dropout (value + U8 mask) bit-exact vs the bespoke.
- **kernelgen — FUSED ARGSORT / TOP-K**: `SortOut::{Values,Indices,Both}` +
  `SortLimit::{Full,TopK}` on `Access::RowSort` — one kernel writes sorted
  values + i32 indices; per-row top-k / bottom-k with a runtime `k_out` and
  shrunk output.
- **kernelgen — IM2COL/unfold**: `Access::Im2Col` 2D conv-lowering structured
  gather (the column matrix `[N, C·kh·kw, oH·oW]`), byte-exact raw-bit gather.
- **kernelgen — F64 scalar launch params**: the scalar-param launch channel is
  dtype-aware (`double` params); f64 dropout the vehicle.
- **kernelgen — BLOCK-SCAN variants** (measured, `BitIdentical`/`Reassociated`):
  the cooperative Kogge-Stone scan extended to reverse + Max/Min + integer
  (I32/I64); FP Max/Min and integer scans are bit-identical to the serial base
  (a design-panel-proven NaN/signed-zero associative combiner).
- **kernelgen — PARTIAL-SELECT top-k** (measured, `BitIdentical`): a streaming
  tiled-bitonic top-k, O(k_in·log²k_out), smem bounded on `k_out` not `k_in` —
  the unique fast path for `k_in > 1024` large-vocab top-k (102.6× the rank base
  at top-10 of 50000, where the full-sort bitonic cannot run). Bit-identical to
  the full-sort top-`k_out` prefix (composition-lemma proven).

### Fixed

- **Build**: plain-shell test linking for `baracuda-optim` /
  `baracuda-transformer-engine` / `baracuda-ozimmu`.
- **partial-select top-k**: init-buffer pad-index saturated at `INT_MAX` (an
  in-contract integer overflow near the i32 `out_idx` cap would wrap a pad index
  negative and tie-beat a real — caught by adversarial review, memory-safety).

## 0.0.1-alpha.76 — 2026-07-08 (FKC contracts import through Fuel end-to-end; `baracuda-kernelgen` published — live JIT unblocked)

The release both Fuel sessions are waiting on: `baracuda-kernelgen` is now **on
crates.io** (so Fuel constructs `BaracudaSynthesizer` behind its `jit` feature —
the last gate on live end-to-end JIT), and a raw Baracuda-generated FKC bundle
now **imports through Fuel's real `import_bundle_str` end-to-end** (proven by a
two-repo acceptance harness against Fuel's actual importer, residual-divergence
list empty).

### Added

- **`baracuda-kernelgen` published** (was `publish = false`). The supported
  surface is the `seam` feature (the frozen `Synthesizer` impl); the generator
  internals are alpha-fluid — pin exact versions.
- **Bespoke NaN-propagating relu kernel family**
  (`unary_relu_propagating_fp.cu`, f32/f64/f16/bf16 + 16 launchers) for Fuel to
  rebind `OpKind::ReluElementwise` to, per Fuel's 2026-07-08 decision (relu =
  NaN-propagating, torch parity). On-device: bit-identical to the generated
  kernelgen relu across full 16-bit sweeps and 64M/32M f32/f64 sweeps,
  contiguous and strided, memcheck clean.

### Fixed

- **op_kind spellings** now match Fuel's dispatch table verbatim (29 mapped
  primitives; unmapped roots are honest misses — one unknown `op_kind` fails a
  WHOLE Fuel bundle). All 29 proven through Fuel's live importer. The Relu
  withhold (a NaN-semantics divergence caught by adversarial review) was lifted
  after Fuel pinned the propagating convention.
- **Bundle schema**: backend token casing; `## <kernel>` section headings via a
  shared `bundle()` assembler (Fuel silently drops headingless blocks);
  named accept inputs with truthful five-flag `LayoutSpec` maps;
  `dtype_rule: passthrough(in0)` (the old spelling silently dropped the output
  dtype from Fuel's binding key); `in_place: false` (the old value inverted
  Fuel's §4.6 semantics); the precision block re-emitted with only Fuel schema
  keys; cost as Fuel expression keys; `layout_guarantee` on outputs;
  `shape_rule: same_as(in0)`; `awkward_layout_strategy`.
- **Contracts can no longer lie** (adversarial review, 18 findings, 3 critical):
  cells with baked-broadcast or flipped operands are withheld (honest miss —
  the kernel facts are unspeakable in the current schema); strided cells now
  truthfully advertise `broadcast_stride0: accepted` (projecting Fuel
  `strided_input=true`); fused contracts are withheld from bundles (Fuel's
  `FusedOps` table has no matching names and an unknown name is bundle-fatal)
  while the JIT seam keeps shipping them as bare blocks (Fuel stores unparsed).

### Build

- CI: feature-gated surfaces (cuvs, kernelgen seam/nvrtc) now compiled + tested;
  workspace-wide `clippy -D warnings` green (~180 warnings swept); the fmt check
  pins `--style-edition 2024` explicitly with a one-time strict-2024 sweep.

## 0.0.1-alpha.75 — 2026-07-08 (window pooling + row sort — the IR-expansion ramp is COMPLETE)

The final two increments of the `baracuda-kernelgen` IR-expansion ramp (0a–#8). The
generator IR can now express the functionality of the bespoke kernel surface across
every access class the roadmap chartered: elementwise (+multi-output), reductions,
row-reductions, contraction, layout views, gather, scatter/histogram, prefix scan,
sliding-window pooling, and row sort/argsort. Both increments adversarially reviewed;
each review's confirmed findings fixed and mutation-verified.

### Added

- **Sliding-window pooling (`Access::Window`, ramp #7)** — max / min / sum / avg pool
  along the innermost axis with stride, dilation, and padding (both avg divisor
  policies), output axis downsampled. One-thread-per-output emitter; every input tap
  bounds-checked (a wrong caller `out_len` cannot OOB-read). 17 gates, each
  mutation-checked. On-device: 12 checks pass, four sanitizers clean, `max_pool` at
  **102% of the copy-bandwidth ceiling** (the bespoke fixed-window pools ride cuDNN —
  no math-matched sibling). AOT-only honest miss; keying additive.
- **Stable row sort / argsort (`Access::RowSort`, ramp #8)** — ascending/descending,
  always the stable `(key, original-index)` pair-sort (unique total order ⇒
  deterministic, base ≡ variant byte-identical); NaN-greatest ordering (torch
  convention) with NaN payloads and `-0.0` preserved raw-bit. Values-sort plus an
  I32-output argsort (mutually consistent). Base = any-`k` rank sort; variant =
  bitonic smem pair-sort (k ≤ 1024 launch precondition), **1.59× the bespoke stable
  `msort`** on device — and the audit surfaced that the bespoke stable tie-break is
  not input-order-preserving, while the generated argsort matches
  `torch.sort(stable=True)`. 212 device checks + four sanitizers clean. The
  adversarial review's headline catch (an `int` tie index that was also the load
  address — OOB past 2³¹ on the any-k base) is fixed (`long long` end-to-end) and
  re-validated on device.

### Fixed

- `baracuda-cuvs-sys`: all 74 feature-gated FFI items documented (the `cuvs` feature
  is never compiled in CI, so `missing_docs = deny` had never fired on it).

### Build

- Workspace `rustfmt.toml` pinning `edition`/`style_edition` 2024.

## 0.0.1-alpha.74 — 2026-07-04 (prefix scan + JIT-envelope conform)

Two changes; the seam surface bump unblocks Fuel's JIT adoption path.

### Added

- **Prefix scan (`Access::Scan`)** in `baracuda-kernelgen` — cumsum / cumprod /
  cummax / cummin along the innermost (contiguous) axis, with inclusive/exclusive
  and forward/reverse. A serial-fold **base** (`BitIdentical`, serves every
  dtype/direction incl. integer + reverse) plus a **forward FP Sum/Prod block-scan
  variant** (Kogge-Stone warp scan + cross-warp offset + cross-chunk carry,
  re-emitted headerless inline; `ReassociatedDeterministic`). AOT-only honest miss
  on the Fuel seam; keying additive (`baracuda-kernels-types` untouched). On-device
  (RTX 4070 sm_89): all correctness cases pass, four compute-sanitizer tools clean;
  the block-scan hits **227 GB/s** (copy-bandwidth ceiling, 43× the bespoke naive
  scan), the base 17×. Adversarially reviewed (7 minor findings, all fixed and
  mutation-verified: header-light `±inf` identity, exclusive-only warp shuffle,
  gate-rejection test coverage, reverse block-scan declined to the base pending
  device validation).

### Changed

- **`BaracudaSynthesizer` conforms to the frozen JIT envelope** (`fuel-kernel-seam`
  **0.10.2 → 0.10.3**). Fuel froze the §5.2 two-step handover and Baracuda now builds
  against it: `take_kernel` is a **trait** method (Fuel calls it via `&dyn
  Synthesizer`); `synthesize` returns the light `JitResponse::Synthesized {
  entry_point }`; `take_kernel` hands back the **envelope** `SynthArtifact` (the
  debug-only `.cu` source and the recipe are dropped — the re-fuse `pattern:` rides
  in the contract, `decompose` is the region Fuel holds); `ArtifactKind` is
  loadable-only `{Ptx|Cubin}` and a non-loadable stub returns `Declined` (no
  unloadable placeholder ever crosses the seam); the compile budget is read
  per-request from `JitRequest.budget`. The on-device nvrtc handover
  (`JitRequest` → `Synthesized` → `take_kernel` → real PTX artifact) passes
  end-to-end on sm_89. See
  [`docs/fuel-reply-jit-envelope-reconcile-2026-07-04.md`](docs/fuel-reply-jit-envelope-reconcile-2026-07-04.md).

## 0.0.1-alpha.73 — 2026-07-04 (kernel specialization — generated kernels replace the bespoke surface)

The kernel-specialization release. `baracuda-kernelgen` grows from an
elementwise emitter into a value-numbered-DAG IR + backend that generates
device kernels across the bespoke surface — reductions, contractions, layout
views, gather/scatter — each generated form measured against its bespoke
counterpart before it ships. The IR was then expanded increment-by-increment
(each one adversarially reviewed) until it can express the functionality in the
bespoke kernels, and the mixed-dtype dispatch key was wired to Fuel's Model-A
per-operand dtype tuple. No public API removals; the `seam`/`nvrtc` surfaces
are additive. See the `docs/fuel-*` channel for the Fuel-side agreements.

### Added — the specialization engine (items 01–10)

- **Value-numbered DAG IR** (`ScalarExpr` graph with consumer counts) — a shared
  subtree is emitted once, so multi-use bodies dedup instead of recomputing.
- **Layout `View` IR** as a recognition carrier — the generator recognizes a
  transposed/strided read and fuses `body(transpose(input))` into one pass
  (fused transposed reads beat the bespoke transpose+op by 3.6×–27× on-device).
- **Strided / multi-axis / keepdim reductions** — outer/middle/multi-axis
  geometry classified on the schedule; block-per-row cooperative last-axis
  reduction (4.4× on-device over the naive strided path); exact integer
  (`long long`) accumulation for integer reductions.
- **`Access::Contraction` (ORDER-3 / MatMul)** with a `ContractionKey` on the
  `StructureKey` and a split-K outer-axis reduction variant (go/no-go rematch vs
  cuBLAS: correctness exact, schedule 0.25× → 0.95× of cuBLAS after split-K).
- **Per-arch dispatch-table routing oracle** — the §7 vendor-exclusion mechanism
  (route a structure key to generated vs vendor per arch) with an automated
  variant-gate loop closed end-to-end.
- **Packed `half2`/`bf162` vectorization** for f16/bf16 elementwise, and a
  cross-pass materialization variant (Softmax's shared `exp` cached per row).

### Added — the IR-expansion ramp (increments 0a–#5, each adversarially reviewed)

- **0a** scalar-fn vocabulary broadening (18 unary + 6 binary intrinsics).
- **0b** comparison predicates + u8 mask output.
- **0c** integer compute dtypes + bitwise/logical ops.
- **0d** `Coord(axis)` leaf (the output coordinate as a computable value).
- **0e** reduction `Prod` + fused post-expr + heterogeneous output dtype.
- **#1 MULTI_OUTPUT** — N outputs from one shared body-DAG.
- **#2 RowReduce role generalization** — fused compound backwards (beats the
  bespoke backward by 95×–5976× where the reduction fuses the epilogue).
- **#3 layout/shape node wiring** — fused transposed reads (see View, above).
- **#4 GATHER** — data-dependent index-tensor reads (`ReadIndex::Indexed`).
- **#5 SCATTER + ATOMIC_HISTOGRAM** — data-dependent writes
  (`WriteIndex::ScatterIndexed`), with a `Nondeterministic` variant fidelity for
  atomic-accumulate scatter.

### Added — Model-A mixed-dtype dispatch key

- **`ElementKind::U32`** (additive, end of the enum — no discriminant shift; the
  `structure_key` token stays version 1 and pre-existing tokens are byte-identical).
  U32 is the Fuel-required index dtype (Fuel is U32-index at graph-build).
- **Per-operand dtype in the FKC `accept` block** — the dispatch key is the
  per-operand dtype tuple assembled from `accept.inputs[i].dtype`, emitted as
  Fuel's plural `dtypes: [..]` TensorDesc field (singular `dtype:` is silently
  dropped by Fuel's importer). Gather / index_select / embedding advertise a
  keyed contract with the verified Fuel `op_kind` spelling and an `oob_policy`
  field; scatter stays an honest miss pending operand-arity negotiation.
- U32 is an **index/address dtype only** — the CUDA backend rejects a U32 value
  plan for a non-indexed op (no u32 arithmetic path opens); on-device gather is
  bit-exact vs the i32 kernel with a clean memcheck.

### Fixed

- **`baracuda-forge`**: nvcc / `lib.exe` output is now piped into build errors
  (previously swallowed), and `cl.exe` is auto-discovered via `vswhere` — a
  silent-toolchain-failure fix for the MSVC build path.
- **e-graph soundness**: removed the unsound `x*0` fold and sign-gated the zero
  identities so NaN constants are never folded away; added exact div-by-pow2 and
  abs/relu rewrite rules; NaN-payload sweep over the Tier-A unary intrinsics.
- **Contract flops** are DAG-counted (a shared subtree charged once, not per use).
- **Split-K variant gate** hardened against flipped views, param bodies, and key
  shape; output-store injectivity guard restored on the general reduction path.

### Performance

- Block-per-row cooperative reduction: **4.4×** on-device over the naive
  last-axis path. Split-K contraction: **0.25× → 0.95×** of cuBLAS. Generated
  elementwise/norm/reduction paths sweep the bespoke audit (generated ≥ bespoke
  everywhere measured); three extract-the-delta perf extractions folded back into
  the generator (strength-reduced fold offsets **2.05×** on the general path; an
  int32 innermost counter puts the generated base at 169.6 vs 165.2 GB/s bespoke).

## 0.0.1-alpha.72 — 2026-06-29 (harden alpha.71 stream-ordered free)

Post-ship hardening of the alpha.71 stream-ordered free, from an adversarial
multi-lens review. Two fixes; no API change. Pull alpha.72 rather than alpha.71.
See [`docs/fuel-reply-stream-ordered-free-2026-06-29.md`](docs/fuel-reply-stream-ordered-free-2026-06-29.md)
(updated for alpha.72).

### Fixed

- **`DeviceBuffer::drop` no longer falls back to a *synchronous* free when the
  async free *call* errors** (driver + runtime). alpha.71's `Drop` dropped
  through to `cuMemFree` / `cudaFree` on any non-success from
  `cuMemFreeAsync` / `cudaFreeAsync`, not only on a missing symbol — and a
  synchronous free of a stream-ordered pool allocation that may still be
  referenced by pending stream work is the exact use-after-free the feature
  exists to prevent. Now the synchronous fallback fires **only** when the async
  free *symbol* is unavailable (genuine pre-CUDA-11.2); on an async-free *call*
  error the block is **leaked** (reclaimed at context/device teardown) rather
  than synchronously freed. The happy path is unchanged — the async free
  succeeds and returns — and the error path is unreachable on a healthy stream.
  This is a defensive-path fix: the common single-stream dispatch path never
  reached the old fallback.

### Documentation

- **Documented the single-origin-stream precondition** on `new_async` /
  `zeros_async` (both crates) and in the Fuel reply. The stream-ordered `Drop`
  free is ordered only against work on the buffer's **origin stream**; a buffer
  consumed on a *different* stream needs an explicit event/cross-stream
  dependency (or `free_async` on a suitably-ordered stream) before it drops.
  Replaces the unqualified "safe by construction" wording. (CUDA's standard
  stream-ordered-allocator contract — stated so a future multi-stream scheduler
  doesn't silently reintroduce a UAF.)
- Corrected the `Drop` rustdoc/comments: the synchronous fallback is the
  pre-11.2 + sync-allocated-buffer path, not a catch-all for async-free errors.

## 0.0.1-alpha.71 — 2026-06-29 (Fuel — stream-ordered free for async dispatch)

Stream-ordered *free* to match the existing stream-ordered *alloc*, so Fuel's
Step E A3 async dispatch can drop the per-op `stream.synchronize()` without
risking use-after-free on scratch / output buffers. A `DeviceBuffer` allocated
via a `*_async` constructor now **retains its origin stream** and reclaims via
`cuMemFreeAsync` / `cudaFreeAsync` on [`Drop`] — the free is enqueued *after*
any kernel still using the buffer, so it's safe by construction with no host
sync and no executor-side lifetime guard. Synchronous callers are completely
unchanged. See
[`docs/fuel-reply-stream-ordered-free-2026-06-29.md`](docs/fuel-reply-stream-ordered-free-2026-06-29.md).

### Added

- **`DeviceBuffer::zeros_async(.., len, stream)`** on both `baracuda-driver`
  and `baracuda-runtime` — stream-ordered allocate-and-zero (`*MallocAsync` +
  `*MemsetAsync` on `stream`). The async counterpart of `zeros`, intended for
  **output buffers** so they free stream-ordered like workspaces do. Retains
  the stream; reclaims via the async free on `Drop`.

### Changed

- **`DeviceBuffer` allocated via `new_async` / `zeros_async` now frees
  stream-ordered on `Drop`** (was: synchronous `cuMemFree` / `cudaFree`
  regardless of how it was allocated). The buffer retains its origin stream
  (a cheap `Arc` clone — `Stream` is `Arc`-backed) and `Drop` enqueues
  `cuMemFreeAsync` / `cudaFreeAsync` on it; freed blocks return to the
  device's stream-ordered memory pool for reuse across a realize chain
  (peak VRAM ≈ live working set, no repeated real `cuMemAlloc`). If the async
  free symbol is unavailable (pre-CUDA-11.2), `Drop` falls back to the
  synchronous free.
  - **No behavior change for synchronous callers.** Buffers from `new` /
    `zeros` / `from_slice` retain no stream and free synchronously exactly as
    before.
  - The explicit consuming `free_async(self, stream)` still works for callers
    that want to free at a specific point rather than at scope exit.

### Verified

- New GPU-gated smoke tests on an RTX 4070 (sm_89, driver 610.47, CUDA 11.2+):
  `async_drop_is_stream_ordered` (driver) launches `vector_add`, then drops the
  two `new_async` input buffers **before** any synchronize — the async free is
  ordered after the kernel, so the 16K-element result is bit-exact;
  `zeros_async_is_zeroed` (driver) and `zeros_async_and_implicit_stream_drop`
  (runtime) confirm `zeros_async` zeroing and implicit-`Drop` reclaim. Existing
  `async_alloc_roundtrip` / `async_alloc_round_trip` (explicit `free_async`)
  still green. (compute-sanitizer not run — unavailable on the local box; the
  ordered-free correctness is exercised functionally by the pending-read test.)

## 0.0.1-alpha.70 — 2026-06-28 (Fuel — device-load telemetry aliases)

Convenience aliases for Fuel's `DeviceLoadSelector` (Step E, Phase B2). Both
underlying reads already shipped in alpha.69 (`Stream::is_complete` /
`nvml::Device::utilization`); this adds thin, read-only aliases matching the
shape Fuel's load-balancer wants. No new dependency, no hot-path impact. See
[`docs/fuel-reply-device-load-telemetry-2026-06-28.md`](docs/fuel-reply-device-load-telemetry-2026-06-28.md).

### Added

- **`Stream::is_idle() -> Result<bool>`** on both `baracuda-driver` and
  `baracuda-runtime` — a load-probe alias of `is_complete()` (wraps
  `cuStreamQuery`/`cudaStreamQuery`; `Ok(true)` idle, `Ok(false)` busy).
  Read-only: never synchronizes the stream or perturbs scheduling. Reflects
  only this process's submissions to the stream.
- **`nvml::Device::gpu_utilization_percent() -> Option<u8>`** — GPU core
  busy-percent in the `Option<u8>` shape a load balancer wants, an honest
  `None` (never a fabricated value) when the driver can't answer. Convenience
  wrapper over `utilization()`. Captures *cross-process* device contention
  (the signal Fuel can't measure itself); pairs with the existing
  `compute_processes()`/`graphics_processes()` for an SM proxy.

## 0.0.1-alpha.69 — 2026-06-20 (Fuel — Profile v1 kernel-seam: handshake + structure_key + FKC generator)

Kernel-specialization / Baracuda↔Fuel **Profile v1** release. The cross-project
kernel-seam contract (FDX tensor ABI + FKC kernel contracts + telemetry + a
connect-time version handshake) was ratified by all parties (Fuel, Baracuda,
Vulkane); this ships Baracuda's conforming surface, reconciled against the FKC
fusion-patterns spec rev 4.

### Added

- **`baracuda-seam`** (new crate) — the Profile v1 kernel-seam handshake: the
  frozen 56-byte `#[repr(C)] SeamHello` negotiation envelope plus the out-param
  C-ABI entry point `baracuda_seam_hello()` that Fuel reads to negotiate a seam
  profile and capability set (Kernel-Seam Interop §3.1/§3.5). Capability bits
  reuse the FDX `BackendProbe` tokens.
- **`structure_key` + `structure_key_token`** (`baracuda-kernels-types`) — the
  canonical input/output layout-class join token, computed once by Baracuda from
  a minimal `OperandDesc` projection and called by Fuel for triple duty
  (telemetry tagging, FKC admissibility predicate, runtime dispatch), with a
  lossless string codec. `structure_key_token` is the one-call cross-boundary
  entry point.
- **`baracuda-kernelgen`** (dev tool, `publish = false`) — the AOT
  kernel-specialization generator: an abstract op IR lowered to CUDA, three
  schedules (vectorized `float4`/`double2` / scalar / strided+broadcast),
  f16/bf16/f32/f64 dtype breadth, and full **FKC contract emission** (provider
  front-matter + `accept`/`return`/`op_params`/`caps`/`cost`/`precision`/
  `determinism` + a declarative `pattern:` block with `extract:` for scalar
  params) plus the `link_registry` roster. Go/no-go validated at **2.03×** on
  sm_89; emitters audited conformant against FKC fusion-patterns rev 4 (incl. a
  GELU-flavor fix — exact-erf kernels now emit `GeluErf`, not the tanh-name
  `Gelu`).

### Fixed

- **`StructureKey.rank`** is the raw iteration rank (the widest operand rank),
  renamed from `eff_rank` so the field no longer implies the (deferred)
  contiguous-axis collapse.

## 0.0.1-alpha.68 — 2026-06-15 (Fuel — CUDA 13.3 / CCCL MSVC build fix)

Build-system release driven by the Fuel team's CUDA 13.3 upgrade. No kernel
or public API surface changes; the existing CUTLASS GEMM kernels were
verified end-to-end (102 GPU smoke tests each) against CUTLASS v4.2.0 and
4.5.2 on driver 610.47.

### Fixed — build

- **CUDA 13.3 CCCL traditional-preprocessor hard error.** CUDA 12.5+ / 13.x
  bundle a CCCL whose `<cuda/std/__cccl/preprocessor.h>` raises a hard
  `#error` (MSVC `C1189`) under cl.exe's legacy "traditional" preprocessor,
  breaking every CCCL-using `.cu` (CUTLASS, cub/thrust). `baracuda-forge` now
  passes `-Xcompiler /Zc:preprocessor` on MSVC hosts (in both `build_lib` and
  `build_ptx`), switching cl.exe to the standard-conforming preprocessor —
  NVIDIA's recommended fix. All forge consumers inherit it.
- **`cudart.lib` link-search.** `baracuda-cutlass-kernels-sys` now emits a
  `rustc-link-search` for the detected CUDA toolkit lib dir, so a binary that
  depends on `baracuda-cutlass` (but not `baracuda-kernels-sys`) links
  `cudart` without requiring the CUDA lib dir to already be on `LIB`.
- **`baracuda-build` Windows lib-dir detection.** `pick_lib_dir` returned the
  bare `lib` rather than `lib\x64` on Windows (where the import libraries
  live), contradicting `CudaInstall::lib`'s documented contract and making
  `CudaToolkit::detect()` disagree with `from_nvcc_path()`. It now prefers
  `lib\x64`; Linux ordering is unchanged. Regression-tested.

### Added

- **CUTLASS version guard** in `baracuda-cutlass-sys`: a `CUTLASS_DIR`
  checkout below v4.2.0 is rejected with a hard error, above v4.5.2 warns
  (the curated kernels are verified across the 4.2–4.5.2 range), and an
  in-range version is confirmed.

## 0.0.1-alpha.67 — 2026-06-10 (Phase 74 — Fuel dense FP GEMM + reduce-to closure)

### Added — kernels

- **Phase 74 — Fuel dense-FP-GEMM + reduce-to facade closure** (Fuel
  ask 2026-06-10; full consumer reply in
  `docs/fuel-reply-fp-gemm-reduce-to-2026-06-10.md`):
  - NEW `gemm_dense_cublas_facade` in `baracuda-kernels-sys` — **12
    flat C symbols** `baracuda_kernels_gemm_dense_{f32, f64, f16,
    bf16}_{run, can_implement, workspace_size}`, cuBLAS-backed
    (`cublasGemmEx` / newly-declared `cublasGemmStridedBatchedEx`).
    Row-major dense GEMM with runtime layout tag (RRR / RCR / CRR),
    flexible leading dims, strided-batch folded into the base symbol
    (`stride 0` = broadcast). f16/bf16 accumulate in f32; f32 is true
    IEEE binary32 (default math mode, NOT TF32); f64 = `COMPUTE_64F`.
    Lock-free context-keyed cuBLAS handle pool (hot-path deviation
    from the transient-handle facade convention; documented hazards).
  - NEW `DenseGemmPlan<T>` typed plan over the same symbols, with
    buffer-bounds (`BufferTooSmall`) validation at the safe layer and
    plan-local `DenseGemmLayout` (CRR has no `LayoutSku` variant yet).
  - NEW `ReduceToPlan<T, N>` facade (`{Sum, Max, Min, Prod} × {f32,
    f64, f16, bf16}`) + `ReduceToOp` in `baracuda-kernels-types` over
    the existing Phase 31/37 `reduce_*_to_*` FFI symbols (no new
    kernels — closes the sys-only facade gap that hid the capability
    from Fuel's alpha.66 audit).
  - `UnaryKind::Step` now dispatches through `UnaryPlan` (contig +
    strided × 4 dtypes; the kernels shipped in Phase 31).
  - Gelu flavor disambiguation docs on `unary_gelu_*` /
    `unary_gelu_erf_*` (bit-identical erf-exact twins) /
    `unary_gelu_tanh_*` (tanh approximation) and
    `UnaryKind::{Gelu, GeluTanh}`.
  - Tests: `dense_gemm_smoke` (3 layouts vs f64 CPU ref, padded lds,
    β-accumulate, strided batch + broadcast, all dtypes, direct-FFI
    binding-table shape, rejection matrix), `reduce_to_plan_smoke`,
    `unary_step_smoke` plan-level extension. All green on RTX 4070.

## 0.0.1-alpha.66 — 2026-06-07 (driver VRAM introspection)

- **`Device::vram_info` / `vram_free` / `vram_total`** wrapping
  `cuMemGetInfo_v2` (Fuel ask — powers Fuel's `BackendRuntime` and
  VRAM-pressure backend selection). Current-context caveat
  documented. See `ROADMAP.md` for detail.

## 0.0.1-alpha.65 — 2026-06-05 (Phases 72 + 73)

- **Phase 73 — Cross-impl bench follow-ups**: `FlashDecodingPlan`
  (split-K seq_q=1 decode, 12-16× vs the pre-fix path),
  warp-cooperative QKᵀ (2-2.6× at K≤2048), concat + reduce perf
  closures, `fa2` promoted to a default feature. See `ROADMAP.md`
  for the per-item detail.

### Added — kernels

- **Phase 72 — Strided FFI siblings for normalizer + shape ops**: closes
  the long-standing ROADMAP item. Authored explicit `_strided_run` /
  `_strided_can_implement` siblings for 7 op families:
  `rms_norm`/`layer_norm`/`softmax`/`log_softmax` (FW + BW × 4 dtypes
  each) + `flip`/`roll`/`permute` (FW × 4 dtypes each). **88 new FFI
  symbols** (44 `_strided_run` + 44 `_strided_can_implement`). Each
  sibling routes to the same underlying launcher as the non-strided
  `_run` — the existing exports already accepted stride arrays and the
  C kernels already honored them; the sibling exists so callers
  building explicit dispatch tables can pick the strided path by name
  (matches the Phase 14/18 convention for binary / unary-param ops).
  Test investment: 7 new direct-FFI smoke tests in
  `tests/strided_siblings_ffi_smoke.rs`, all 7/7 pass on RTX 4070 with
  non-contig fixtures (stride-2 over 2x-padded buffer for the
  norm/softmax/roll ops; transposed view for flip + permute).

## 0.0.1-alpha.64 — 2026-06-03 (Phases 64 + 65 + 66-prep + Tier-2 docs sweep)

The biggest single release in the alpha series — closes Phases 64–71
work + the full release-readiness audit (`_can_implement` companion
contract + Tier-2 cross-crate docs + workspace-wide `missing_docs`
sweep).

### Added — kernels

- **Phase 64 — In-place aliasing contract docs (extended)**: documented
  `x_ptr == y_ptr` safety for Cast / Where / Triu / Tril / Fill /
  Activation BW; explicitly marked Flip / Roll / Permute / RoPE as **not**
  in-place safe (write-before-read by construction).
- **Phase 65a — Reusable SMEM kernel helpers**: new
  `baracuda_smem_row_stager.cuh` (`smem_stage_row`, strided variants,
  `smem_budget_for_arch`) and `baracuda_smem_reduce.cuh`
  (`warp_reduce_{sum,max,min}_f32` + `f64`, cross-warp aggregation
  via `BARACUDA_MAX_WARPS = 32`). Lifts the SMEM staging pattern out
  of `baracuda_moe.cuh` into a reusable kernel-helper library at
  `crates/baracuda-kernels-sys/kernels/include/`.
- **Phase 65b — RMSNorm SMEM staging + in-place**: SMEM-staged
  `rms_norm_smem_kernel<T>` enables `y_ptr == x_ptr` aliasing for
  f32/f16/bf16. 3 in-place proof tests bit-exact vs non-aliased reference.
- **Phase 65c — LayerNorm / Softmax / LogSoftmax SMEM staging +
  in-place**: same pattern, three new `*_smem_kernel<T>` + dispatcher
  pairs. 9 in-place proof tests.
- **Phase 65d — BN / GN / IN in-place contract** (no kernel changes):
  documented the existing two-stage kernel (stage-1 stats-only,
  stage-2 single-read-then-write per cell) as in-place safe by
  construction. **f64 IS in-place safe here**. 12 in-place proof tests
  across f32/f16/bf16/f64.
- **Phase 65d-ext — f64 in-place SMEM normalizers**: added
  `block_reduce_{sum,max,min}_f64` to `baracuda_smem_reduce.cuh`;
  RMSNorm / LayerNorm / Softmax / LogSoftmax SMEM kernels gained `<f64>`
  specializations. f64 now uses the in-place fast path under the same
  contig + last-axis preconditions as f32. 4 new f64 in-place proof tests
  (16/16 in-place tests green on RTX 4070).
- **Phase 66-prep — `_can_implement` companion fanout (~2030 symbols)**:
  baracuda's stated FFI convention is one host-side validator per `_run`
  symbol. Audit found ~2026 `_run` symbols missing a `_can_implement`.
  Closed completely across four rounds — 59 C-side macros extended,
  ~2030 Rust extern declarations added. Every `_run` FFI symbol in
  `baracuda-kernels-sys` + `baracuda-transformer-engine-sys` now has
  a `_can_implement` validator.

### Added — new optional sibling crates (Phases 66-71, shipping with this alpha)

- **`baracuda-flashinfer`** + **`baracuda-flashinfer-sys`** — Phase 46+66.
  Safe wrapper for FlashInfer's inference-serving kernels (paged-KV decode
  + prefill + ragged prefill + append, cascade LSE-merge, sort-free top-K
  / top-P / min-P sampling, per-row sampling, FP8 KV decode, spec-decode
  via ChainSpeculativeSampling). Feature-gated behind `flashinfer` on
  `baracuda-kernels`.
- **`baracuda-nvshmem`** + **`baracuda-nvshmem-sys`** — Phase 69.
  Host-side NVSHMEM wrapper: symmetric-heap RDMA (sibling to NCCL's
  collectives). Feature-gated behind `nvshmem`.
- **`baracuda-nvimagecodec`** + **`baracuda-nvimagecodec-sys`** — Phase 70.
  Unified GPU image-codec wrapper (JPEG / JPEG2000 / PNG / TIFF / WebP);
  supersedes the standalone `baracuda-nvjpeg`.
- **`baracuda-cuvs`** + **`baracuda-cuvs-sys`** — Phase 71.
  RAPIDS cuVS vector-search wrapper (IVF-Flat + brute-force k-NN; L2 /
  cosine / inner-product distance). Linux-only.
- **`baracuda-tensorrt` shim feature** — Phase 68.
  Bundled vtable-dispatch C++ shim required to actually call TensorRT
  (NVIDIA ships no flat C ABI). Gated behind the `shim` feature.

### Documentation

- **README** — cargo-features table 4 → 18, workspace-layout +14 missing
  crates, ARCHITECTURE rewritten Phase 14-71, OP-MATRIX swept 11
  false-deferred claims (Pool family, Segment BWs, EmbeddingBag Max,
  BatchedOrmqrWy complex, GgufMmvq f16/bf16, paged FlashAttention, etc.),
  ROADMAP updated.
- **Per-crate READMEs** authored for 8 crates that previously fell back
  to the workspace README on crates.io (flashinfer{,-sys}, megatron,
  optim, ozimmu{,-sys}, transformer-engine{,-sys}).
- **5 stale crate-level `//!` docs** rewritten — kernels, nvjpeg, cudnn,
  cublas, nccl all had Phase-0/Phase-5-era "v0.1 covers X" preambles
  that didn't match the alpha.63 surface; now accurate.
- **13 `-sys` crate "safe-wrapper" pointer** added — every `-sys` crate
  now points downstream readers at its safe-wrapper sibling.
- **~35 executable doctests** added across cublas / cudnn / cufft /
  cusolver / cusparse / cutensor / cuvs / curand / runtime / types.
- **8 examples/ directories** created for the major safe wrappers
  (cublas/cudnn/cufft/cusolver/curand/nccl/runtime/driver).
- **`[workspace.lints]` clause** added to root Cargo.toml + per-crate
  `[lints] workspace = true` propagation (70 crates).
- **Workspace-wide `missing_docs` sweep** (~6900 one-line docs) closed
  every undocumented public item across 13 `-sys` crates. Workspace lint
  promoted from `warn` → `deny` as a regression guard.

### Added — tests

- 12 in-place proof tests for BN/GN/IN (Phase 65d) + 4 new f64 in-place
  proof tests for RMSNorm/LayerNorm/Softmax/LogSoftmax (Phase 65d-ext).
- `bincount_smoke.rs` (4 tests) — direct-FFI coverage for
  `baracuda_kernels_bincount_{i32,i64}_run`.
- `paged_kv_append_smoke.rs` (4 tests) — direct-FFI lifecycle for
  FlashInfer paged-KV append.
- `baracuda-cudf/tests/cudf_smoke.rs` (9 tests) — closed the zero-test
  red flag.
- `baracuda-types-derive` (21 tests, 10 integration + 11 unit) — proc-macro
  positive paths + rejection paths.

### Fixed

- 95 `clippy -D warnings` CI failures (stylistic + unused imports + Rust
  2024 `unsafe_op_in_unsafe_fn` migration via `cargo fix`).
- 10 GGUF-K-block test names allowed via `#[allow(non_snake_case)]`.
- `map_status_pub` + `alibi_dispatch` `#[allow(dead_code)]` for
  feature-gated callers (`xformers_sparse24` / `fa2` respectively).
- `FusedLinearCrossEntropyBackwardPlan::desc` `#[allow(dead_code)]` (BW
  pass is a pure dy-scalar broadcast that doesn't read the descriptor).
- Pre-existing `baracuda-cuvs` crate-level doctest used wrong Result error
  type — would have always failed if anyone ran it; fixed to
  `Box<dyn std::error::Error>`.

---

## Unreleased (queued for next alpha)

(Empty — alpha.64 just shipped.)

---

## 0.0.1-alpha.63 — 2026-05-30 (Phase 63)

### Added

- **FA2 saved-tensor wiring for downstream autograd**: new FFI symbol
  `baracuda_kernels_fa2_sdpa_lse_size` (dense sibling of the varlen
  helper from Phase 59b) + `# LSE saved-tensor contract` sections on
  FW + BW trailblazers. NEW docs guide
  `docs/guides/fa2-saved-tensor-contract.md`.
- 12 new tests (3 host `_lse_size` sanity + 5 FW→BW roundtrip + 4 BW
  feature backfill).

### Notes

- LSE has been a documented FW output since alpha.56 (Phase 42); Phase
  63 just added the size helper and wiring clarity that downstream
  autograd integrators were asking for.

## 0.0.1-alpha.62 — 2026-05-30 (Phase 62)

### Added

- **Strided in-place op support**: lifts the in-place aliasing contract
  from contig-only (Phase 61) to strided. 11 new `affine_inplace` FFI
  symbols (4 contig int backfill + 7 strided fp/int). Same-pointer
  aliasing on strided trailblazers documented as a stable public
  contract under `stride_x == stride_y`.
- NEW `baracuda_kernels_types::strides_equal` host helper.
- 39 new tests (14 host-only + 17 GPU smoke + 8 aliasing-contract proof);
  2229+/0 regression on RTX 4070.

## 0.0.1-alpha.61 — 2026-05-30 (Phase 61)

### Added

- **In-place op family completion (contig)**: 2 new `bf16` / `f16`
  `affine_inplace` FFI symbols with f32 scalars. Same-pointer aliasing
  safety documented as a stable public contract on unary / binary /
  ternary trailblazers (covers ~30 unary + 20 binary + parameterized
  unary launchers across all dtypes).
- Unblocks Fuel's planned in-place op fanout (16+ unary + 4 binary +
  Clamp + PowI families) with zero new symbols per family.

## 0.0.1-alpha.60 — 2026-05-29 (Phase 60)

### Added

- **FA2 head_dim {160, 224, 512} expansion via EricLBuehler/candle
  fork**: 2184/0 regression. Closes the FA2 FW head_dim gap relative to
  upstream FlashAttention v2.8.3 + GQA / ALiBi / sliding / softcap.

## 0.0.1-alpha.59 — 2026-05-28 (Phase 59)

### Added

- **Phase 59a**: FA2 FW expansion to full v2.8.3 head_dim set + GQA /
  ALiBi / sliding / softcap.
- **Phase 59b**: FA2 BW + varlen; closes Fuel's FA2-retirement
  requirements.
- **Phase 59c**: Flash SMEM race fix; regression re-validation.

## 0.0.1-alpha.58 → 0.0.1-alpha.45

Phase 30–58 release-by-release detail is preserved in `ROADMAP.md`'s
phase log. Major milestones in this band:

- **Phase 57** — Megatron-LM TP primitives (composition-only).
- **Phase 56** — Ring Attention (Apache-2.0 reference).
- **Phase 55** — TransformerEngine FP8 cast + delayed-scaling recipe.
- **Phase 54** — xFormers block-sparse SDPA + 2:4 structured sparsity.
- **Phase 53** — bitsandbytes NF4 dequant + GEMV.
- **Phase 50–52** — Mamba-2 SSD + causal-conv1d; vendor cleanup.
- **Phase 49** — NVIDIA Apex multi-tensor optimizer kernels.
- **Phase 48** — Marlin + AWQ W4A16 GEMM (both, side by side).
- **Phase 46** — FlashInfer Tier-1 (paged decode, cascade, sampling).
- **Phase 44/44b** — ozIMMU Ozaki DGEMM (with Windows port).
- **Phase 43** — DeepSeek-AI mHC.cu HyperConnection.
- **Phase 42** — Dao-AILab FlashAttention v2 Tier-1.
- **Phase 30** — `GemmPlan` gains cuBLAS-backed dispatch (3× speedup
  at M=32 f16 decode batch).

## Pre-Phase-30

See `ROADMAP.md` "Historical phase log" for the alpha.1 → alpha.45 band
covering the original kernel matrix build-out (Phases 1–29).

---

## Conventions

- Each phase is a self-contained scope completed before publish (no
  partial phases per release). Unfinished phases accumulate in
  "Unreleased" above until the next published alpha rolls them up.
- **Memory entries** live under
  `~/.claude/projects/c--Users-cires-OneDrive-Documents-projects-baracuda/memory/`
  with one `project_phase<N>_complete.md` per phase — they carry
  load-bearing context (gotchas, surprises) that doesn't fit a
  user-facing changelog.
- **Feature gates** are called out per release — see `README.md`'s
  cargo-features table for what each feature enables.
