# baracuda Roadmap

The live backlog of outstanding work — deferrals from completed phases
plus the long-arc 1.0-freeze items. Categories below are roughly
ordered by current priority; specific items are ordered by impact ×
effort within each category. Authoritative status per op lives in
[`OP-MATRIX.md`](OP-MATRIX.md); historical phase summaries live in
[`ARCHITECTURE.md`](ARCHITECTURE.md).

`main` is at **v0.1.0-alpha.17** (2026-10-24; `baracuda-cuda-emit` 0.22.0); see
`CHANGELOG.md` for what is published versus merged (merging is not a publish). The per-phase
write-ups below are a historical log (see the note at the end of this
paragraph); `CHANGELOG.md` has the release-by-release record. The 6 critical
GPU test crates (baracuda-kernels, baracuda-optim, baracuda-megatron,
baracuda-nccl, baracuda-transformer-engine, baracuda-ozimmu) ran **2280+
tests, zero failures** on RTX 4070 (sm_89) as of the last full-suite
measurement (`baracuda-kernels` alone 2180/0 across 513 binaries);
`baracuda-kernelgen` (published alpha.76-78, retired at alpha.79; now `unpopped` + `baracuda-cuda-emit`) was at 589/0
under the seam feature before the carve-out; that figure is not re-measured. **alpha.68–77 shipped the kernel-specialization codegen ramp** —
the IR-expansion arc (increments 0a–#8: op vocabulary → multi-output →
RowReduce roles → layout/shape nodes → gather → scatter → scan → window →
sort) plus the post-ramp backlog (base_offset/rope, where/select,
hetero-multi/dropout, fused argsort, top-k/bottom-k, im2col, f64 scalar
params, block-scan + partial-select measured variants) and the CapturedRun
`_doff` WriteSlice. Earlier: Phase 74 (Fuel dense-FP-GEMM + reduce-to
facade closure — see the Phase 74 entry below) shipped alpha.67; Phases
64–71 shipped with alpha.64 and 72–73 with alpha.65 (the phase write-ups
below are kept for technical reference; their "in-progress" framing
predates those releases).

**Phase 65a (shipped alpha.64)** — SMEM staging
infrastructure for the normalizer-family retrofit. Adds two
reusable kernel-helper headers under
`crates/baracuda-kernels-sys/kernels/include/`:

- `baracuda_smem_row_stager.cuh` — cooperative load/store helpers
  for the "one block per row, all threads stage a row in SMEM"
  pattern. Supports contig + strided variants and a runtime
  per-arch SMEM-budget helper.
- `baracuda_smem_reduce.cuh` — warp + block reductions (sum/max/min)
  using warp-shuffles + cross-warp SMEM aggregation. Lifts the
  pre-existing `warp_reduce_sum`/`warp_reduce_max` from
  `baracuda_moe.cuh` into a shared header + adds `block_reduce_*`.

Both headers are independently testable + designed to be reused
across any future per-block multi-pass kernel (not just norms —
also future fused activations, dropout-with-recompute, etc.).

Phase 65b will use these headers to retrofit the 6 normalizer
families (RMSNorm, LayerNorm, Softmax, LogSoftmax, BatchNorm,
GroupNorm; InstanceNorm delegates to GroupNorm) for SMEM-staged
single-global-read + single-global-write — enabling in-place
dispatch (`y_ptr == x_ptr`) for the dominant last-axis-contig
case AND providing a 1.2-2× perf win even in the out-of-place
case (cuDNN's normalizer pattern). The legacy global-read kernels
stay as fallback for dims exceeding SMEM budget.

Phase 65 audit finding (recorded for context): the current
normalizer kernels read input from global memory 2-3 times per
output cell (no SMEM cache layer), making them silently UNSAFE
for same-pointer aliasing. The retrofit fixes this for the
common case + ships a `_max_inplace_dim` helper so callers can
check before dispatch.

**Phase 74 (complete; shipped alpha.67, 2026-06-10)** closes Fuel's
2026-06-10 coordinated ask (dense FP GEMM +
broadcast-reverse reductions; see
`docs/fuel-reply-fp-gemm-reduce-to-2026-06-10.md` for the full
consumer-facing reply). The goal it serves: after Fuel binds these,
their `register_cuda_kernels` shrinks to `Op::Copy` D2H only — no
non-baracuda CUDA code left in Fuel.

- **Dense FP GEMM family** (the real gap): NEW
  `gemm_dense_cublas_facade` in `baracuda-kernels-sys` — 12 flat C
  symbols `baracuda_kernels_gemm_dense_{f32, f64, f16, bf16}_{run,
  can_implement, workspace_size}`, cuBLAS-backed (`cublasGemmEx` /
  `cublasGemmStridedBatchedEx`, the latter newly declared). Layouts
  RRR / RCR / **CRR** as a runtime tag (CRR = col-major A, the
  grad-weight shape — first family to offer it), flexible leading
  dims (row-slice views, the Fuel noncontig-matmul cases), batch
  folded into the base symbol with element strides (`stride 0` =
  broadcast). f16/bf16 accumulate in f32; **f32 is true IEEE
  binary32** (default math mode, NOT TF32 — differs from
  `GemmPlan<f32>`'s CUTLASS TF32 SKU); f64 = `COMPUTE_64F`.
  Handle lifecycle is a lock-free context-keyed handle POOL (a
  deliberate deviation from the transient-handle facade convention —
  GEMM is too hot for per-call `cublasCreate`/`Destroy`, whose
  destroy hides a device-syncing `cudaFree`). NEW typed plan
  `DenseGemmPlan<T>` in `baracuda-kernels/src/gemm/dense_gemm.rs`
  over the same symbols, with plan-local `DenseGemmLayout`
  (`LayoutSku` has no `Crr`; unifying the vocabularies stays with
  the layout-planner backlog item).
- **Reduce-to-shape (Ask 2) needed ZERO kernel work** — Fuel's audit
  premise was stale: `reduce_{sum,max}_to_{f32,f64,f16,bf16}`
  shipped in alpha.46 (Phase 31) and `{min,prod}` in alpha.52
  (Phase 37), exactly the requested contract. The audit missed them
  because the symbols were sys-only. Facade-gap class closed: NEW
  `ReduceToPlan<T, N>` (`{Sum, Max, Min, Prod} × 4 FP dtypes`, NEW
  `ReduceToOp` in kernels-types) + `UnaryKind::Step` now dispatching
  through `UnaryPlan` (contig + strided, 4 dtypes — the other
  sys-only facade gap Fuel flagged).
- **Gelu flavor docs** (Fuel info item): explicit erf-exact /
  bit-identical-alias / tanh-approximation notes on all three
  `unary_gelu*` sys families + `UnaryKind::{Gelu, GeluTanh}` —
  prevents the next consumer repeating Fuel's 2-week tanh-flavor
  mis-registration. No deprecation of the erf twins in the alphas.
- Tests: `dense_gemm_smoke` (15: 3 layouts vs f64 CPU ref, padded
  lds, β-accumulate, strided batch + broadcast, f64/f16/bf16,
  direct-FFI binding-table shape, can_implement + BufferTooSmall
  rejections, 12-thread handle-pool concurrency),
  `reduce_to_plan_smoke` (8: plan-level, incl. strided input,
  stride-0 broadcast input + empty-set identity),
  `unary_step_smoke` extended with plan-level cases (incl. NaN /
  ±0.0 inputs).

**Phase 64 (shipped alpha.64)** closes baracuda's documentation gap
on five additional
kernel families that are structurally per-thread-isolated and
therefore safe to dispatch with same-pointer aliasing, but lacked
the explicit FFI-level aliasing contract. Documented as stable
public contract on the trailblazers: **Cast** (safe IFF source and
dest dtypes have the same byte width — e.g. f32↔i32, f16↔bf16),
**Where** (`a == y` or `b == y` safe), **Triu / Tril**
(`input == output` safe), **Activation BW** (`dx == saved` or
`dx == dy` safe, applies to all of relu/gelu/silu/tanh/sigmoid/
elu/leaky_relu/mish/hardswish/hardsigmoid/erf/erfc backwards),
**Fill** (trivially write-only). Also added **NOT-safe warnings**
on Flip / Roll / Permute / RoPE — these have shape-permuting
access patterns where two threads concurrently touch each cell,
making same-pointer dispatch silent data corruption (an earlier
audit suggested they were safe; deeper analysis shows they aren't).
NEW docs guide at `docs/guides/inplace-op-coverage.md` — single
source of truth on which kernels can be in-place-dispatched. Test
investment: 8 new aliasing-contract proof tests in
`crates/baracuda-kernels/tests/inplace_aliasing_extended_smoke.rs`
covering the 5 safe families. No new FFI symbols, no new CUDA
kernels — pure documentation + test work consolidating the
in-place coverage matrix.

**alpha.66 (Fuel-ask)** exposes per-device VRAM queries on the
Driver-API `Device`: `vram_free()` / `vram_total()` / `vram_info()`
wrapping `cuMemGetInfo_v2`. `vram_info()` is the core accessor (one
driver call returning `(free, total)`); the split accessors delegate
to it. Cheap (single driver call, no kernel launch or stream sync) so
callers can poll at sub-realize granularity without caching; errors
surface as typed `Error`s (e.g. `CUDA_ERROR_DEINITIALIZED` after
`cuCtxDestroy`) rather than panicking. Mirrors the shape Fuel already
gets from Vulkan's `VK_EXT_memory_budget` so the optimizer's
backend-selector (Picker 2 / `VramPressureSelector`) needs no
per-backend branches. **Current-context caveat documented**:
`cuMemGetInfo` takes no device argument and reports for the context
active on the calling thread, so the numbers describe `self` only when
the caller has this device's context current; `total_memory()`
(`cuDeviceTotalMem`) remains the per-device, context-independent total.
No new FFI symbols (the `cuMemGetInfo_v2` PFN already existed); 1 new
GPU smoke test (RTX 4070) asserting the three accessors agree with each
other and with `cuDeviceTotalMem`.

**Phase 63 (alpha.63, Fuel-ask)** closes the FlashAttention
saved-tensor wiring gap for downstream autograd integration. NEW
`baracuda_kernels_fa2_sdpa_lse_size(batch, num_heads, seq_q) -> usize`
dense LSE size helper (sibling of the existing `_varlen_lse_size`
from Phase 59b). The FA2 forward v1 + v2 have written `softmax_lse`
since alpha.56; what was missing was the size helper for
pre-allocation + clarity on the FW→saved-LSE→BW pattern. **Load-bearing
"LSE saved-tensor contract" documented** on the FW + BW trailblazers
naming the exact handoff: pre-allocate via `_lse_size`, pass same
f32 buffer to FW as output and BW as input, ALiBi/sliding-window/
softcap parameters must match between FW and BW. NEW docs guide at
`docs/guides/fa2-saved-tensor-contract.md` showing the wiring
pattern downstream autograd frameworks should use. BW head_dim cap
confirmed at 256 (matches Fuel's Vulkan limit); hd160/224/512 BW
remains structurally not supported by FA2 per Phase 60, callers
fall back to bespoke `SdpaBackwardPlan`. Test investment: 12 new
tests (3 host-only `_lse_size` sanity + 5 GPU FW→BW roundtrip
proofs across f16/bf16 × head_dim × causal/noncausal + 4 BW
feature-surface tests for sliding window / softcap / ALiBi /
all-features composed — backfills the BW feature-test gaps in
`fa2_backward_smoke.rs`). Option B (recompute-LSE backward
variant) rejected: 2× backward compute for zero functional
benefit when the saved-tensor pattern already works. PagedAttention
backward filed as "ask if needed".

**Phase 62 (alpha.62, Fuel-ask)** lifts the in-place op contract
from contig-only (Phase 61) to strided. 11 new affine in-place FFI
symbols: 4 contig int dtype backfill (`i32`/`i64`/`u8`/`i8`
matching the forward affine dtype matrix) + 7 strided variants
across the full forward-strided dtype set (`f32`/`f64`/`i32`/`i64`/`u8`/`bf16`/`f16`).
Same-pointer aliasing safety on the unary / binary / ternary strided
trailblazers documented as a stable public contract: aliasing is
safe IFF the aliased input's stride array equals `stride_y`
element-for-element. NEW `baracuda_kernels_types::strides_equal`
host helper for callers to validate the precondition before
dispatching. Zero new bespoke CUDA kernels for the elementwise
unary/binary/ternary families — their existing strided launchers
are aliasing-safe under the contract (per-thread access pattern is
read-then-write at the same cell, identical to the contig case).
Test investment: 14 new host-only unit tests + 17 new GPU
direct-FFI smoke tests for the new affine in-place surface +
backfill for Phase 61's bf16/f16 + 7 aliasing-contract proof tests
on contig + strided trailblazers (also backfills the Phase 61
contig contract that shipped without test coverage). Multi-pass
families (Softmax / LayerNorm / RMSNorm) explicitly out of scope.

**Phase 61 (alpha.61, Fuel-ask)** completes the 4-dtype matrix on
the in-place affine helper (`baracuda_kernels_affine_inplace_{bf16,f16}_run`,
+2 FFI symbols) and documents same-pointer aliasing safety on the
unary / binary / ternary contig elementwise trailblazers as a stable
public contract. Unblocks Fuel's planned in-place op fanout (16+
unary in-place op families + 4 binary in-place op families +
ClampInplace + PowIInplace) with zero new baracuda symbols per
family — Fuel dispatches the forward symbol with `x_ptr == y_ptr`
(or `a_ptr == y_ptr` for binary). Half-precision in-place affine
kernels use the same upcast-to-f32 / downcast-to-storage pattern as
the forward `affine_contig_kernel_{f16,bf16}`; scalars are `f32`
through the FFI matching the forward convention.

**Phase 60 (alpha.60) corrects a Phase 59a inaccuracy** — head_dims
{160, 224, 512} FW is NOT permanently out-of-scope as alpha.59 claimed;
the Candle fork has carried them since 2023 (PR #245 by Laurent
Mazare for hd160/192/224/256; PR #2688 by Michael Feil restored hd224
after a prior upgrade had removed it; PR #3417 by Eric Buehler added
hd512 with the SMEM-opt-in pattern). Phase 60 vendors the 12 missing FW
.cu files from those Candle PRs into baracuda's FA2 tree (8 hd160/224
from `EricLBuehler/candle@main`; 4 hd512 from `huggingface/candle@5430d32c`).
**BW path NOT extended** — hd160/224 fall on FA2 BW kernel's
`kBlockKSmem = (kHeadDim % 64 == 0) ? 64 : 32` constraint (BW
atom_layout assumes 64); hd512 needs `kBlockM = 32` to fit any
SMEM budget but BW kernel_traits static-asserts `kBlockM >= 64`.
Upstream FA2 and the Candle fork ship no BW for these three either —
this limitation is fundamental to FA2's BW algorithm. The Phase 60
BW experiment + reasoning is documented in
`crates/baracuda-kernels-sys/vendor/flash-attention/VENDOR.md`,
in code comments at the dropped registration sites, and in
`FA2_BW_SUPPORTED_HEAD_DIMS` (kept at `{32, 64, 96, 128, 192, 256}`).
Callers needing BW at hd160/224/512 transparently fall back to the
bespoke 3-kernel SDPA BW pipeline (the only path supporting them
previously, anyway).
+12 new FW smoke tests in `fa2_hdim_fanout_smoke`.

Phase 59a + 59b add the full FA2 v2.8.3 FW + BW + varlen surface
(head_dims 32-256, GQA, ALiBi, sliding window, softcap) closing
Fuel's FA2-retirement requirements (+48 new tests). Phase 59c
(consolidation pass) fixed a pre-existing parallel-test race in the
bespoke flash kernel's SMEM-carveout call surfaced by Phase 59a's
hdim fanout, plus migrated `flash_sdpa_backward_smoke` to force the
bespoke backend on f16/bf16 (Phase 59b made FA2 the default BW
backend for fp16/bf16, breaking source-compat for the existing
bespoke smoke tests). Phase 42-44 add three
opt-in backends behind cargo features (none on the default build
path), Phase 49 adds the `baracuda-optim` sibling crate (Apex
multi-tensor Adam / LAMB / SGD) under the `optim` cargo feature,
and Phase 55 adds the `baracuda-transformer-engine` sibling crate
(NVIDIA TransformerEngine FP8 cast + delayed-scaling recipe,
Apache-2.0) under the `tensor_engine` cargo feature — sm_89 caveat:
the FP8 wins on Ada are bandwidth-saving only (KV cache, weights);
tensor-core FP8 MMA throughput equals BF16, so the recipe is
forward-compatible with Hopper / Blackwell where the MMA win also
materializes:

- **Phase 42**: Tri Dao's Flash Attention v2 (BSD-3) Tier-1 vendor —
  head_dim=128, fp16+bf16, sm_80, FW only — exposed as
  `BackendKind::FlashAttentionV2` on `FlashSdpaPlan` under the `fa2`
  feature. Heuristic routes long-context (seq_q×seq_k ≥ 1M) shapes
  to FA2; `PlanPreference::prefer_backend` overrides.
- **Phase 43**: DeepSeek-AI's mHC.cu (MIT) Tier-1 vendor — static-H,
  bf16 only — exposed as `HyperConnectionPlan` under the `mhc`
  feature. Replaces the bare residual `y = x + sublayer(x)` with a
  learned `n×n` Sinkhorn-Knopp doubly-stochastic mixing matrix.
- **Phase 44 + 44b + 44c**: ozIMMU Ozaki-scheme DGEMM — synthesizes
  FP64 GEMM from S² int8 tensor-core matmuls — wired as opt-in
  `BackendKind::Ozaki { slices }` on `GemmPlan`'s f64 path. NEW
  sibling crates `baracuda-ozimmu-sys` + `baracuda-ozimmu`.
  Phase 44 (alpha.56) vendored enp1s0/ozIMMU + cutf submodule
  (Linux-only); Phase 44b (alpha.57) clean-forked the whole stack —
  cutf submodule eliminated (~360 LOC of useful utilities folded into
  baracuda; ~2,200 LOC of duplicates deleted), portable `Uint128`
  unblocks Windows, LD_PRELOAD path removed.
  **Phase 44c (alpha.57, no version bump)** folds in the RIKEN-RCCS
  `accelerator_for_ozIMMU` perf-enhancement variants: `EF`
  (group-wise error-free summation), `RN` (nearest-rounding split),
  `H` (= EF + RN), plus n-blocking on the int8 cublas call (chunk
  `n > 12288` into 8192-wide pieces). Variants selected via the
  `BackendKind::Ozaki { slices }` discriminant's high-3-bits field
  (`ozaki_slices::ef(8)` etc. helpers in `baracuda-kernels-types`).
  Source-compatible with Phase 44b callers — `slices: 8` still
  decodes as Base/S=8. Default f64 GEMM stays on CUTLASS/cuBLAS
  DGEMM (bit-exact); Ozaki is opt-in for callers accepting the
  "comparable to DGEMM at S≥8" precision contract.
  Algorithm + reference implementations from Ootomo/Ozaki/Yokota
  (base) and Uchino/Ozaki/Imamura (Phase 44c variants) — see
  `crates/baracuda-ozimmu-sys/ATTRIBUTION.md`.

**Phase 45 (alpha.56, no version bump yet)** ships two pure-Rust
zero-new-CUDA composition wins over existing kernels:

- **`SmoothQuantLinearPlan<TIn, TWQ>`** composes the existing Phase 8.3
  `quantized_linear_w8a8` kernel + `fill_<dt>` broadcast for the
  per-tensor activation scale. Caller arrives with pre-smoothed-and-
  quantized int8 activations + int8 weights from the offline
  SmoothQuant Python flow (mit-han-lab/smoothquant, MIT, Xiao et al.
  ICML 2023 — algorithmic; not in scope). ~360 LOC Rust; dtype matrix
  matches `QuantizedLinearPlan` exactly (TIn ∈ {f32, f64}; TWQ = S8).
- **`RopeScaledTableBuilder` + `RopeScaling` enum** (Linear / YaRN /
  LongRoPE) — host-side cos/sin table builder feeding the existing
  Phase 36 `rope_apply_<dt>_run` kernel. YaRN (jquesnelle/yarn MIT,
  arXiv:2309.00071) implements §3.2 NTK-by-parts frequency
  interpolation + §3.3 attention-temperature absorption into cos/sin.
  LongRoPE (microsoft/LongRoPE MIT, arXiv:2402.13753) multiplies
  inv-freq by caller-supplied per-dim factors (evolutionary search
  is offline + out of scope). ~470 LOC Rust + 6 host-side unit tests +
  3 GPU integration smoke tests. Existing Phase 36 `RopeApply*` types
  source-compat preserved.

**Phase 47 (alpha.56, no version bump)** ships **Fused Linear Cross-
Entropy** — a single-kernel port of LinkedIn's Liger-Kernel FLCE
(BSD-2-Clause, clean-room CUDA reimplementation; no Liger source
vendored). The plan fuses the lm_head GEMM (`logits = input @
weight^T`) with the cross-entropy reduction into a single chunked
outer loop, **never materializing the `[BT, V]` logits tensor**. At
BT=16K, V=128K (Llama-3-class), this saves **5–10 GiB of activation
memory**. The chunk_size heuristic mirrors Liger's:
`chunk_size = next_pow2(ceildiv(BT, ceildiv(V, H)))` capped at 2048.

- NEW `FusedLinearCrossEntropyPlan<T>` + `FusedLinearCrossEntropyBackwardPlan<T>`
  for f32 / f16 / bf16 / f64; NEW `LossKind::FusedLinearCrossEntropy`
  variant.
- 16 new bespoke FFI symbols: per-row fused softmax+CE+gradient ×
  per-row-cast (None mode) × scalar-finalize (Mean/Sum) × in-place-
  scale (BW), each across 4 dtypes; plus 1 count-non-ignore helper.
- NEW `cublasGemmEx` FFI binding for f16/bf16 GEMM with f32 accumulator
  (existing `cublas{S,D}gemmStridedBatched` covers the f32/f64 cases).
- BW design: `grad_input` and `grad_weight` are produced during the FW
  pass (loss-reduction scale already folded in). The BW call multiplies
  them by `dy_scalar` (a host f32). Fast-path: `dy=1.0` (the typical
  "CE is the last layer" case) emits zero kernels.

Tier 2 deferred: `label_smoothing`, `lse_square_scale`, `softcap`,
`ce_weight` (per-class), `return_z_loss`. All are scalar / per-class
parameters Liger threads through the same kernel; adding them is
mechanical fanout.

**Phase 46 (alpha.57, no version bump — Checkpoint A)** ships **three
FlashInfer cherry-picked kernel families** for vLLM-style serving +
sort-free sampling + cascade attention. NVIDIA / FlashInfer-community
v0.6.12 (Apache-2.0, commit `eee0d75f`) was surgically cherry-picked
(~12 kLOC across 25 headers; NOT a wholesale wrap) into
`crates/baracuda-kernels-sys/vendor/flashinfer/`. Three new plan
families behind the opt-in `flashinfer` cargo feature:

- **`BatchPagedDecodePlan`** + **`PagedKvAppendPlan`** — batched
  paged-KV decode (the missing vLLM primitive) + decode-time KV-cache
  append into the paged store. Companion to existing
  `KvCacheAppendPlan` (contiguous-cache append, unchanged from Phase
  6.5). `head_dim ∈ {64, 128, 256}` × `{f16, bf16, f32}` × kHND
  layout × `DefaultAttention<false, false, false, false>` (no mask /
  no sliding-window / no soft-cap / no ALiBi). `BlockManager` /
  `BlockTable` (the free-list + refcount + fork/CoW allocator) is
  caller-owned per the Phase 46 brief — Fuel provides it.
- **`TopKTopPSamplingPlan`** — sort-free combined TopK / TopP / MinP
  / TopK+TopP sampler. Single-kernel rejection sampling; much faster
  than baracuda's existing argsort + softmax + multinomial decode
  pipeline. f32 probs + i32 output. Deterministic mode wired
  through.
- **`CascadeAttentionPlan`** — LSE-aware merge of partial attention
  states (`(v, s) <- merge((v, s), (v_other, s_other))`). The
  building block for prefix-cache sharing across requests — system
  prompts, RAG context reuse. Pairwise in-place merge in Tier 1;
  many-way `MergeStates` FFI-exposed but plan-wrapping deferred.

NEW `BackendKind::FlashInfer` + `RandomKind::Multinomial` SKU
discriminants. ~25 new FFI symbols (Checkpoint A — sampling +
cascade + paged-KV append launchers). Six MSVC-portability patches to
vendored headers documented in
`vendor/flashinfer/VENDOR.md`. Three `#[ignore]` smoke tests.

**Checkpoint B (paged decode launcher)** is staged for a follow-up
revision — the launcher hits an MSVC nvcc template-deduction issue
at the `cudaLaunchKernel((void*)kernel, …)` call site
(`cudaLaunchKernel_ptsz` per-thread-default-stream overload conflict).
The Rust `BatchPagedDecodePlan` + FFI declarations + vendored
headers are in place; only the `.cu` launcher TU is excluded from
the build.

**Phase 51 (alpha.57, no version bump)** ships **arbitrary-mask FW
SDPA** as an optional path on `FlashSdpaPlan` — closing the FA2 Tier-1
gap and unlocking speculative decoding (EAGLE / Medusa / lookahead),
MoE expert masking, prefix-LM, and sliding-window-with-sinks. NEW
optional `mask: TensorRef<f32, 4>` field on `FlashSdpaArgs`; when
`Some(...)`, routes to a bespoke arbmask SDPA kernel that adds an f32
`[B, H, Q, K]` additive bias to `S = Q·K^T·scale` before softmax.

- 8 new FFI symbols (4 fp dtypes × `_run` + `_can_implement`) under
  `baracuda_kernels_sdpa_{f32,f16,bf16,f64}_arbmask_run`. New header
  `baracuda_attn_arbmask.cuh` reuses the Phase 6.6 online-softmax tile
  pipeline; 1 new `.cu` instantiation file.
- Mask is **always f32** (decoupled from QKV precision; keeps the
  FFI surface from combinatorial blowup). Use `-INFINITY` cells for
  exact suppression; finite values are arbitrary additive biases.
- Composes correctly with `is_causal`: kernel applies causal first,
  then adds mask (`-INF + finite == -INF`, so causal cells stay
  suppressed regardless of mask).
- Phase 42 FA2 vendor untouched — FA2 v2.8.3's `Mask` template has
  no hooks for per-cell additive biases; bolting one in would require
  modifying the vendored kernel template (vendor-drift cost > benefit
  at the small-Q decode shapes where arbmask is most useful).
- Runnable example at
  `crates/baracuda-kernels/examples/speculative_decode_compose.rs`;
  design rationale at
  [`docs/guides/spec-decode.md`](docs/guides/spec-decode.md).
- BW deferred (Tier 2 — same deferral cadence as FA2).

Tier 2 deferred: BW pass (training-time arbmask gradients), GQA
broadcast on arbmask (would require host-side mask broadcast or stride
plumbing through the FFI), paged-KV + arbmask (lands with the
FlashInfer cherry-pick).

Next: the Phase 46+48 mainstream-techniques roadmap (FlashInfer
cherry-pick, Apex optimizers, Marlin/AWQ) synthesized from the recon
round documented in `~/.claude/projects/.../memory/MEMORY.md`.
Phase 50 (Mamba-2 SSD + causal-conv1d) shipped 2026-05-28.
Phase 50b (Mamba-1 selective_scan) shipped 2026-05-28 — completes
state-space LLM coverage; powers Mamba-7B, Falcon-Mamba,
Codestral-Mamba.

**Phase 55 (alpha.57, no version bump)** ships **TransformerEngine
FP8 cast + delayed-scaling recipe** — clean-room hand-port of the
NVIDIA TransformerEngine (Apache-2.0) cast/recipe subset, gated
behind the `tensor_engine` cargo feature.

The differentiated value of TE is the **per-tensor delayed-scaling
recipe with amax history** for stable FP8 training. That's the
load-bearing piece — `scale = max_representable / max_amax_in_history`
over a sliding-window ring, with the amax fed in by a fused
cast+amax kernel.

NEW sibling crate pair:
- `baracuda-transformer-engine-sys` — raw FFI to the C-ABI shim
  (`csrc/baracuda_te_shim.cu`, ~530 LOC). Apache-2.0 vendor +
  attribution at `ATTRIBUTION.md`.
- `baracuda-transformer-engine` — safe wrapper. `Fp8Recipe` RAII
  handle (amax_history ring + scale + scale_inv scalars), generic
  `Fp8CastPlan<TIn>` for f32/f16/bf16 → FP8 with running amax,
  `Fp8DequantPlan<TOut>` for the reverse.

Both formats supported: E4M3 (max=448) for fwd/weights, E5M2
(max=57344) for grads. `Fp8Recipe::update_after_pass(&stream)`
reduces the amax history, computes the new scale, advances the
write pointer.

**No cuDNN dep**: the cast/recipe paths don't need it — only
`fused_attn` does, and we skip that (baracuda Phase 17/42 covers
it). **No pybind11**: raw C ABI.

**Sm_89 reality check (RTX 4070)**: Ada has FP8 storage + cast
intrinsics, but tensor-core FP8 MMA throughput equals BF16. So on
this hardware the FP8 wins are bandwidth-saving only (KV cache,
weight storage, activation memory). The recipe machinery is
forward-compatible with Hopper (sm_90a) / Blackwell (sm_100) where
the MMA throughput win also materializes.

Out of scope (each one overlaps an existing baracuda phase or
needs deps we want to avoid):
- `normalization` (Phase 5 RMSNorm / LayerNorm)
- `fused_rope` (Phase 14/36/41)
- `fused_attn` (Phase 17/42; the cuDNN 9.3+ dep)
- `fused_softmax` (Phase 5)
- `activation` (Phase 3/31)
- `gemm` (Phase 1+24+30)
- `comm_gemm_overlap` / `nvshmem_api` (Hopper-only)
- `fused_router` (Phase 8 + 20 MoE)
- `hadamard_transform`, `newton_schulz`, `swizzle`, `permutation`
- `multi_tensor` (Phase 49 Apex)
- `dropout` (caller can compose)
- All Python bindings (`pytorch/`, `jax/`)

10 GPU smoke tests, all green on RTX 4070. The cast plan is fused
(one kernel for cast + amax reduction); the recipe update + init
each take one launch.

**Phase 54 (alpha.57, no version bump)** ships **xFormers cherry-pick:
BlockSparseAttention + 2:4 structured sparsity GEMM** — clean-room
hand-port of the facebookresearch/xformers (BSD-3-Clause) algorithmic
reference for the two sparsity families that don't overlap with any
existing baracuda surface.

Goal A — `SdpaBlockSparsePlan` (gated behind the
`xformers_blocksparse` cargo feature). Block-sparse SDPA FW where the
attention mask is a per-block boolean pattern
`[B, H, num_blocks_q * num_blocks_k]` (uint8). Only the active
(q_block, k_block) pairs participate in the QK^T matmul +
online-softmax accumulation — masked blocks are skipped entirely
(no K/V load, no compute). Real wall-clock speedup on long-context
attention with known sparse patterns (sliding-window with sinks,
BigBird-style local+global, dilated attention).

- 8 new FFI symbols (4 fp dtypes × `_run` + `_can_implement`) under
  `baracuda_kernels_sdpa_{f32,f16,bf16,f64}_block_sparse_*`. NEW
  header `baracuda_sdpa_block_sparse.cuh` reuses the Phase 6.6
  online-softmax tile pipeline (one block per `(b, h, qb)`; iterates
  only the active k-blocks).
- Differentiated from Phase 51's arbitrary-additive-mask path: the
  arbmask kernel still iterates every k-block and just adds an f32
  bias to S = Q·K^T before softmax (O(QK) compute). Block-sparse
  actually *skips* masked blocks.
- Tier-1 constraints: `block_size ∈ [1, 64]`, `d_k == d_v ≤ 128`,
  FW only, optional causal mask composes with the pattern.

Goal B — `GemmSparse24Plan` (gated behind the `xformers_sparse24`
cargo feature). 2:4 structured-sparsity GEMM accepting pre-compressed
`[M, K/2]` weights + `[M, K/8]` uint16 metadata. The 2:4 pattern is
the hardware-supported sparsity scheme on Ampere+ sparse tensor cores.

- 11 new FFI symbols × 3 dtypes (`{f32, f16, bf16}`):
  `baracuda_kernels_gemm_<dt>_sparse24_inflate`,
  `..._sparse24_gemm_run`, `..._sparse24_gemm_can_implement`,
  `..._sparse24_gemm_workspace_bytes`.
- **Tier-1 implementation strategy**: `inflate-then-dense-matmul`.
  An inflation kernel reconstructs the dense `[M, K]` weight in
  caller-supplied workspace, then a reference dense GEMM runs.
  Correctness first; the sparse-tensor-core hardware speedup
  (`mma.sp.sync.aligned` / cuSPARSELt) is deferred to Tier 2.
- Tier-1 is *NOT* faster than dense cuBLAS — the API + compression
  format are the Phase 54 deliverable. Tier-2 backend with
  cuSPARSELt or hand-rolled `mma.sp.sync` lands separately.
- New `AttentionKind::BlockSparseAttention = 9` variant
  (`#[non_exhaustive]` so source-compat).

What we deliberately did NOT vendor from xFormers (algorithmic
reference only — no upstream source files were copied):
- xFormers' "memory-efficient attention" — overlaps with baracuda's
  Phase 6.2 SDPA + Phase 6.6 FlashSdpa + Phase 42 FA2.
- xFormers' fused biases / RoPE / norm — overlaps with baracuda's
  Phase 14 / 36 / 41.
- xFormers' Triton kernel paths — no Triton toolchain in baracuda
  (consistent with Phase 47 Liger FLCE which also hand-ported from
  Triton-reference to C++/CUDA).

Tier-2 deferred: BW pass (training-time sparse-attention gradients),
GQA broadcast on BlockSparse, paged-KV + BlockSparse, sparse-tensor-
core perf backend for 2:4 GEMM (cuSPARSELt or `mma.sp.sync` inline-
PTX).

Attribution + LICENSE + AUTHORS at
`crates/baracuda-kernels-sys/vendor/xformers/` (clean-room port — no
upstream source files are vendored verbatim; the directory carries
license attribution only).

---

## Phase 50b — Mamba-1 selective_scan (complete; alpha.57, 2026-05-28)

Completes the state-space LLM coverage that Phase 50 explicitly
deferred. Phase 50 shipped Mamba-2 SSD chunk-scan, which is correct
for Mamba-2 / Codestral-Mamba / Falcon-Mamba / Zamba2 — but every
Mamba-1-shipping LLM (Mamba-7B, the broader Mamba-1 family) uses the
original `selective_scan` op family, not SSD. Phase 50b adds the
sibling Plan family alongside the existing SSD path; the `mamba`
cargo feature gates both.

- **Mamba-1 selective_scan** (Gu + Dao, Apache-2.0) hand-port at
  `crates/baracuda-kernels-sys/kernels/ssd/selective_scan_*.cu`.
  Shape contract `(B, L, D, N)` with optional `D[d]` skip, optional
  SiLU-gated `z[t, d]` tail, optional `delta_bias[d]` + optional
  `softplus(delta)` mapping — all 9 args of the upstream
  `selective_scan_fn` are wired. Dtypes: f32 / f16 / bf16 (complex
  deferred — no shipping Mamba-1 model uses it).
- **`SelectiveScanPlan`** + **`SelectiveScanBackwardPlan`** under
  `attention/` (sibling to `SsdChunkScanPlan`). FW caps state at
  `N ≤ 256`; BW uses a two-pass record-then-reverse pipeline with
  `B * D * L * N * sizeof(T)` workspace.
- **New `AttentionKind::SelectiveScan = 8`** variant added to
  `baracuda-kernels-types` (`#[non_exhaustive]` so source-compat).
- **Vendor metadata**: same `crates/baracuda-kernels-sys/vendor/mamba/`
  directory as Phase 50 — no new LICENSE / AUTHORS files; `VENDOR.md`
  updated to note the additional `selective_scan/` source files.
- **17 new FFI symbols** total: 3 FW runners + 3 FW can-implement +
  3 BW runners + 1 workspace-bytes helper + 4 module-internal
  launchers. Symbols `baracuda_kernels_selective_scan_{f32,f16,bf16}_{run,backward_run,can_implement}`
  + `baracuda_kernels_selective_scan_workspace_bytes`.
- **Smoke tests** (3 new): `selective_scan_smoke` (FW vs CPU
  reference across 4 option combinations + f16 / bf16 loose-tol),
  `selective_scan_bw_smoke` (BW finite-diff for `du` / `ddelta` /
  `dA` + finiteness for `dB` / `dC` + topology rejection check),
  `mamba1_block_smoke` (end-to-end: `causal_conv1d` + selective_scan
  full-option chain + residual).

Caller contracts:

- `dA`, `dB`, `dC`, `dD`, `d_delta_bias` MUST be zero-initialized
  before BW launch — kernel uses `atomicAdd`.
- `du`, `d_delta`, `dz` are deterministic (one writer per cell).
- Optional-input presence must match between FW and BW (e.g. if FW
  passed `d_skip`, BW must supply `d_d`; the plan rejects the
  mismatch at `run` time).

Trailblazer-only scope; deferred for future phases:

- **Complex selective_scan** — reserved in upstream but no shipping
  Mamba-1 LLM uses it.
- **Variable-length sequences** (`cu_seqlens` packed batches).
- **Paged SSM state** — analog of paged-attention.
- **Hybrid Mamba + Attention architectures** (Jamba, Zamba) —
  caller-side orchestration over baracuda primitives.

---

## Phase 50 — Mamba-2 SSD + causal-conv1d (complete; shipped alpha.57)

Opens the state-space LLM class — Mamba-2 8B, Codestral-Mamba,
Falcon-Mamba, Zamba2. Mamba-1 `selective_scan` shipped in
Phase 50b (alpha.57); see that section.

- **causal-conv1d** (Tri Dao, BSD-3-Clause) hand-port at
  `crates/baracuda-kernels-sys/kernels/conv/causal_conv1d_*.cu`.
  Depthwise per-channel causal cross-correlation; widths 2/3/4;
  optional SiLU; f32/f16/bf16/f64. `CausalConv1dPlan` +
  `CausalConv1dBackwardPlan` exposed at the top of the
  `baracuda-kernels` facade (not under `conv/`, which is
  cudnn-gated). BW is FW-recompute style — dx deterministic, dw/db
  via atomicAdd.
- **Mamba-2 SSD chunk-scan** (Tri Dao + Albert Gu, Apache-2.0) hand-
  port at `crates/baracuda-kernels-sys/kernels/ssd/ssd_chunk_scan_*.cu`.
  Shape contract `(B, L, H, D, N)`; f32/f16/bf16 (no upstream f64).
  `SsdChunkScanPlan` + `SsdChunkScanBackwardPlan` under
  `attention/` (SSD-as-attention duality). FW caps state at
  D, N ≤ 256; BW tighter at 64 (SMEM budget). BW is two-pass —
  record states pass 1 + reverse-time gradient pass 2.
- **Vendor metadata**: `crates/baracuda-kernels-sys/vendor/causal-conv1d/`
  + `.../vendor/mamba/` with LICENSE + AUTHORS + VENDOR.md.
- **Smoke tests** (5 new): `causal_conv1d_smoke`, `causal_conv1d_bw_smoke`,
  `ssd_chunk_scan_smoke`, `ssd_chunk_scan_bw_smoke`, `mamba2_block_smoke`.
- **30 new FFI symbols** total.
- **New `AttentionKind::SsdChunkScan` variant** added to
  `baracuda-kernels-types` (`#[non_exhaustive]` so source-compat).

Trailblazer-only scope; deferred:

- **Variable-length sequences** (`cu_seqlens` style).
- **Paged SSM state** (analog of paged-attention).
- **Mamba-2 chunk-aware perf kernel**: the FFI accepts `chunk_size`
  but the trailblazer kernel runs the sequential per-(b, h)
  recurrence. The chunk-scan decomposition is a perf optimization
  that produces bit-identical outputs; a future phase will route
  through baracuda's GEMM stack for intra/inter chunk matmul.
- **Hybrid Mamba + Attention architectures (Jamba, Zamba)** —
  caller-side orchestration over baracuda primitives.

## Phase 53 — bitsandbytes NF4 vendor (complete; alpha.57, 2026-05-28)

Opens the **QLoRA-trained Llama / Mistral / Qwen inference class** on
the HuggingFace Hub. NF4 (NormalFloat 4-bit) is the dominant 4-bit
format for QLoRA-trained prebuilts — distinct from GGUF Q4_0
(symmetric int4*scale; baracuda Phase 8) and AWQ int4 (asymmetric +
zp). NF4 uses a 16-entry **non-uniform quantile codebook** derived
from the inverse CDF of `N(0, 1)` — dequant is a 16-entry lookup,
not arithmetic.

### What shipped

- **NEW `Nf4DequantizePlan<T>`** — bulk unpack `[N/2, K]` u8 → `[N, K]`
  T. Primarily a debug / weight-export tool; inference path uses the
  fused GEMV variants below.
- **NEW `Nf4MmvqPlan<T>`** — fused dequant + matrix-vector multiply
  (M=1 single-vector decode). `out[n] = Σ_k codebook[W_q[n, k]] ·
  absmax[n, k/bs] · y[k]`.
- **NEW `Nf4MmvqMultiMPlan<T>`** — same op for `M ∈ {1, 2, 4, 8}`
  reusing each weight gmem read across all M activation rows
  (Phase 33 GGUF multi-M pattern, applied here to NF4).

11 new FFI symbols (3 dequant + 2 M=1 GEMV + 6 multi-M GEMV). Vendor
metadata at `crates/baracuda-kernels-sys/vendor/bitsandbytes/{LICENSE,
AUTHORS,VENDOR.md}` (MIT, Dettmers et al. arXiv:2305.14314). The 16
codebook constants are reproduced bit-identical to upstream as a
device-side switch + a host-side `NF4_CODEBOOK: [f32; 16]` const +
`nf4_pack_weight` host quantize helper for caller weight-prep + tests.

### Cargo feature gate

NEW `bnb_nf4` on both `baracuda-kernels-sys` and `baracuda-kernels`,
default OFF. Implies `sm80`. The Rust plan types compile
unconditionally (mirroring the Phase 46 FlashInfer precedent) so the
public API surface is stable regardless of whether the feature is
enabled; the FFI dispatch helpers are `cfg`-gated and the `not`
variants return `Unsupported`.

### Pack layout (matches bitsandbytes upstream `Linear4bit`)

- **Weight** `[N/2, K]` u8 — two 4-bit codes per byte. Row `n` lives
  at byte `(n/2)*K + k`; low nibble for even `n`, high nibble for
  odd. N must be **even**.
- **Absmax** `[N * (K/block_size)]` f32 — per-output-row, per-K-block
  scale. `block_size` typically 64.
- **Output** `[M, N]` (GEMV) or `[N, K]` (dequant) in T_act ∈
  {f16, bf16}.

### Out of scope (deferred)

- **8-bit optimizers** (`Adam8bit`, `Lion8bit`) — Phase 49 Apex
  multi-tensor optimizers already cover the optimizer-step surface.
- **LLM.int8()** vector-wise W8A8 with FP16 outlier path — obsoleted
  by SmoothQuant (Phase 45) + Phase 8 int8 GEMM.
- **FP4** — different format from NF4 (different codebook); a
  separate phase if/when a caller asks.
- **Double quantization of scales** — Tier-2 follow-up. The Phase 53
  plan reads `absmax` from device memory directly.
- **PyTorch ATen wrappers** — bitsandbytes is a Python C extension;
  all Python binding glue is stripped from the vendored sources.

### Tests

3 smoke test files under `crates/baracuda-kernels/tests/`:
`nf4_dequant_smoke.rs` (host-only codebook constants + monotonicity
checks; `#[ignore]` device dequant roundtrip), `nf4_gemv_smoke.rs`
(`#[ignore]` f16 + bf16 M=1 GEMV), `nf4_multim_smoke.rs` (`#[ignore]`
M ∈ {1, 2, 4, 8} multi-M vs M=1-looped + host-only unsupported-M
rejection test).

### Tolerances measured

- Roundtrip dequant (f32 path): `< 1e-6` (bit-equivalent — same
  codebook + same absmax applied on host vs device).
- M=1 GEMV f16: `< 0.02 * max_ref`.
- M=1 GEMV bf16: `< 0.04 * max_ref` (bf16's narrower 8-bit mantissa
  widens the tolerance vs f16's 11-bit).
- Multi-M vs M=1-looped: `< 0.01 * max_ref` (same math, only the
  final f16-store ulp drift differs).

NF4 quantization itself is lossy — end-to-end vs original fp32 weight
is `~1e-2` relative error class. The kernel matches
*dequantize-then-matmul* tightly; the lossy step is upstream of the
GPU.

## Phase 48 — Marlin + AWQ 4-bit GEMM (complete; alpha.57, 2026-05-28)

Two complementary 4-bit GEMM vendors completing the "4-bit hub
coverage" started in Phase 53 (NF4). Each opens a separate slice of
the production-LLM 4-bit inference space:

- **Marlin** (IST-DASLab, Apache-2.0 + §3 patent grant) — state-of-
  the-art W4A16 GEMM for the decode-batch regime, reports ~3.87×
  speedup over FP16 GEMM at M ∈ [1, 32] on Ampere / Ada per the
  paper. **Symmetric** int4 (zero-point fused into dequant as
  `q - 8`). Vendored at `crates/baracuda-kernels-sys/vendor/marlin/`.

- **AWQ** (mit-han-lab, MIT — no patent grant) — natively supports
  the **most-deployed 4-bit format on the Hugging Face Hub**
  (Llama / Mistral / Qwen prebuilts published as `*-AWQ`).
  **Asymmetric** int4 with explicit per-group zero-points; loads
  directly from HF checkpoints without repack. Vendored at
  `crates/baracuda-kernels-sys/vendor/awq/`.

- **GPTQ → Marlin repack utility** — pure-Rust host-side bridge
  converting GPTQ-format asymmetric int4 weights into Marlin's
  symmetric layout via zero-point absorption. Lives at
  `crates/baracuda-kernels/src/gemm/gptq_to_marlin.rs`. Trailblazer
  implementation — uses identity intra-fragment permutation (the
  upstream Marlin `_perm` / `_scale_perm` tables are documented as
  follow-up scope); act_order=True checkpoints are rejected with
  a clear error message (caller can re-quantize with desc_act=False
  or wait for the Phase 48 follow-up).

### What shipped

- **NEW `Int4MarlinGemmPlan<f16>`** — fp16-only (upstream is
  fp16-only; bf16 deferred). Group size 128 or per-channel. sm_80 /
  sm_86 / sm_89 (sm_90 NOT supported — Marlin requires a WGMMA
  rewrite for Hopper).
- **NEW `Int4AwqGemmPlan<f16>`** — fp16-only. Group size 64 or 128.
  OC must be divisible by 64; IC must be divisible by
  `32 * split_k_iters`.
- **NEW `gptq_to_marlin_repack(GptqWeights) → MarlinWeights`** host
  utility (no GPU dependency).

### FFI surface

- `baracuda_kernels_int4_marlin_gemm_f16_run` + `_can_implement`
  (gated behind `marlin`).
- `baracuda_kernels_int4_awq_gemm_f16_run` +
  `_workspace_bytes` + `_can_implement` + `_dequantize_f16_run`
  stub (gated behind `awq`).

### Cargo feature gates

NEW `marlin` and `awq` on both `baracuda-kernels-sys` and
`baracuda-kernels`, both default OFF. Each implies `sm80`. Rust
plan types compile unconditionally; FFI dispatch helpers are
`cfg`-gated and return `Unsupported` when the feature is off.

### Vendor source patches

- **Marlin**: `--expt-relaxed-constexpr` added to nvcc args (the
  upstream `Marlin` kernel calls a constexpr `ceildiv` from inside
  a `__global__` function).
- **AWQ**: stripped `<torch/extension.h>` and `<c10/cuda/CUDAGuard.h>`
  includes; removed the upstream `gemm_forward_cuda(...)` host
  wrapper (replaced by the C-ABI launcher at
  `kernels/quantize/awq_launcher.cu`); rewrote `__asm__ __volatile__`
  → `asm volatile` (GCC-only syntax vs. MSVC-portable). The launcher
  inline-includes the patched .cu file (mirroring the `bnb_nf4`
  pattern from Phase 53) — the .cu is NOT listed as a standalone
  source.

### Out of scope (deferred)

- **Marlin v2 / Sparse-Marlin** — 2:4 structured sparsity extension.
- **Marlin bf16** — upstream `0x64006400` magic-number dequant
  trick is fp16-specific.
- **Marlin sm_90 (Hopper)** — needs WGMMA rewrite.
- **AWQ GEMV path** (`gemv_cuda.cu`) — batch=1 hot path optimization;
  the Phase 48 GEMM kernel handles M=1 acceptably.
- **AWQ bf16** — same dequant magic-number issue as Marlin.
- **GPTQ→Marlin act_order=True** — non-monotonic g_idx
  permutation; current scope rejects with clear error.
- **Strict-fidelity Marlin intra-fragment permutation** — the
  trailblazer repack uses identity permutation along the IC axis;
  follow-up phase will port the upstream `_perm` table for full
  numerical-fidelity validation against an upstream-packed weight
  checkpoint.

### Tests

3 smoke test files under `crates/baracuda-kernels/tests/`:
- `marlin_smoke.rs` — host-only descriptor-validation rejection +
  `#[ignore]` GPU smoke (M=1, N=256, K=128, all-ones weights /
  scales) verifying kernel launches without crashing.
- `awq_smoke.rs` — host-only descriptor-validation rejection +
  `#[ignore]` GPU smoke (M=1, IC=256, OC=64, all-zero weights /
  all-one scales) verifying output ≈ 0.
- `gptq_to_marlin_smoke.rs` — pure-Rust roundtrip on synthetic
  weights: shape-rejection arms, zp-fold correctness (zp=8 → no
  shift; zp=3 → +5 shift; zp=15 → clamp to 0).

### Goals (from the consolidation brief)

- **Goal A** — Marlin: state-of-the-art W4A16 decode kernel. **Met.**
- **Goal B** — AWQ: load HF `*-AWQ` checkpoints directly. **Met.**
- **Goal C** — GPTQ→Marlin bridge for non-Marlin checkpoints. **Met
  (trailblazer; strict-fidelity packer is a follow-up).**

## Phase 56 — Ring Attention (complete; alpha.57, 2026-05-28)

**First Phase 52 NCCL consumer — sequence-parallel attention that
unlocks million-token context length across N GPUs with O(N/P)
memory.** Hand-port of Liu/Yan/Abbeel 2023 (arXiv:2310.01889;
algorithmic reference at <https://github.com/lhao499/RingAttention>,
Apache-2.0 with §3 patent grant — JAX, not vendored — clean-room
CUDA implementation). Tier 1 ships FW only, f16/bf16, head_dim=128.

- **`RingAttentionPlan<T>`** + **`RingAttentionDescriptor`** +
  **`RingAttentionArgs<T>`** under
  `crates/baracuda-kernels/src/attention/ring_attention.rs`. Behind
  the `ring_attention` cargo feature; pulls in `baracuda-nccl` +
  `baracuda-nccl-sys` as optional deps.
- **Bespoke kernel** at
  `crates/baracuda-kernels-sys/kernels/attention/ring_attention_kernel.cu`
  (~480 LOC kernel header + ~390 LOC Rust plan). Tile geometry
  inherits Phase 6.6 FlashAttention (`Br = Bc = 64`, 128 threads/block,
  one block per `(b, h, q_block)`). Online-softmax fold of the
  resident K/V chunk into persistent `(o_acc, m_acc, l_acc)` f32
  accumulator state across rotation steps.
- **Three kernel families** per dtype: per-step kernel (folds one
  K/V chunk's contribution), finalize kernel (divides `o_acc / l_acc`
  → emits `y` in operand dtype + optional `lse`), and a dtype-
  independent init helper (`o_acc = 0`, `m_acc = -INF`, `l_acc = 0`).
- **Ring rotation**: the plan calls
  `Communicator::group_start` → `send` (to `next_peer`) → `recv`
  (from `prev_peer`) → `group_end` for the bidirectional K/V chunk
  rotation between step kernels. K and V are concatenated in scratch
  (kv_scratch_a / kv_scratch_b ping-pong) so the transfer is a single
  send/recv pair per rotation.
- **Causal masking on global indices**: each step kernel takes
  `q_global_base` and `k_global_base` as launch parameters; the
  kernel applies `q_idx_abs > k_idx_abs → mask` consistently
  regardless of which rotation step is active. Whole-block early-
  exit preserved for chunks whose global K range is entirely past
  every owned Q's index.
- **12 new FFI symbols** (`workspace_bytes` + dtype-independent
  `init_run` + 5 per-dtype × 2 dtypes: `step_run` /
  `step_can_implement` / `finalize_run` / `finalize_can_implement`).
- **Caller-staging contract for K/V**: the caller MUST pre-stage this
  rank's initial K chunk + V chunk into `kv_scratch_a` (K first then
  V, concatenated) before calling `run()`. The plan does NO D2D
  copies on the K/V data — only NCCL `send`/`recv` ping-pong between
  the two scratch buffers across rotation steps. `accumulator_scratch`
  sizing is queried via `RingAttentionPlan::accumulator_scratch_bytes`
  (Σ `o_acc + m_acc + l_acc` in f32).
- **Single-rank degenerate case** (`world_size == 1`): the rotation
  loop is a no-op — the plan runs the step kernel once with
  `q_global_base = 0`, `k_global_base = 0` and then finalizes. The
  result is mathematically equivalent to `FlashSdpaPlan` (different
  float order so not bit-identical, but within streaming-softmax
  tolerance). **This is the validation path on single-GPU hardware** —
  the smoke test compares the single-rank Ring Attention output
  against `FlashSdpaPlan` as ground truth (max abs diff `<5e-3` for
  f16, `<2e-2` for bf16 on the synthetic Q/K/V fixtures, both within
  the chosen tolerances).
- **Validation**: 4 smoke tests in
  `crates/baracuda-kernels/tests/ring_attention_smoke.rs`:
  (1) `ring_attention_f16_single_rank_matches_flash_sdpa` — passes;
  (2) `ring_attention_bf16_single_rank_matches_flash_sdpa` — passes;
  (3) `ring_attention_f16_single_rank_causal` — passes (validates
  the `q_global_base`/`k_global_base` masking path with both bases
  at 0 in single-rank); (4) `ring_attention_multi_rank_scaffold`
  (`#[ignore = "requires 2+ GPUs and a multi-process NCCL bringup"]`).
  All 3 active tests pass on RTX 4070 in 2.07s.
- **Complementary to Phase 57**: Ring Attention shards the **sequence**
  dim across ranks; Phase 57's Megatron TP shards the **head** dim.
  They compose naturally — a future phase wires this up.

**Tier 2 deferred**: BW pass (the FW saves `lse` already, so BW is
mechanical follow-up); f32 / f64 dtypes (need bigger SMEM allocations
+ separate tile geometry); head_dim ≠ 128 (need parameterized tile
specializations); GQA broadcast; arbitrary additive mask (composes
naturally with the Phase 51 arbmask kernel — a few extra FFI symbols);
Striped Attention (Brandon et al. 2023 — workload-balanced variant
specifically for causal attention; would close the load-imbalance
windows for causal Ring Attention).

**Hardware-blocked**: multi-rank correctness validation requires
2+ GPUs (or a multi-process NCCL bringup harness). Single-rank
degenerate case validates the kernel math + API surface end-to-end.

## Phase 57 — Megatron-LM TP primitives (complete; alpha.57, 2026-05-28)

**Foundational tensor-parallel (TP) primitives — pure composition over
the Phase 52 NCCL substrate + the Phase 30 cuBLAS GEMM path. NO new
CUDA kernels.** Modern Megatron-LM is framework glue: it wraps
TransformerEngine / Apex for kernels, and its "primitives" are
PyTorch-level wrappers around NCCL collectives. baracuda already has
both the substrate and the kernel building blocks, so Phase 57 is
pure-orchestration Rust.

NEW sibling crate **`baracuda-megatron`** — gated behind the
`megatron_tp` cargo feature on `baracuda-kernels` so non-distributed
consumers (e.g. Fuel) don't pay the dep surface cost. Follows the
Phase 49 / Phase 55 sibling-crate pattern.

- **`ColumnParallelLinearPlan<T>`** — splits W along the OUTPUT
  dimension. Each rank holds `W_local: [out_features/N, in_features]`.
  FW: local `Y_local = X @ W_local^T` + cross-rank `all_gather` into
  `[N * B * out/N]` (NCCL rank-major concatenation; matches
  Megatron's `_gather_along_last_dim` contract). BW: local
  `dX_partial = dY_local @ W_local` + cross-rank `all_reduce(Sum)`
  for `dX`, plus local `dW_local = dY_local^T @ X` (`dW` stays
  sharded — each rank updates its own slice via the optimizer).
- **`RowParallelLinearPlan<T>`** — splits W along the INPUT dimension.
  Each rank holds `W_local: [out_features, in_features/N]` and
  consumes a pre-sharded `X_local: [B, in_features/N]`. FW: local
  `Y_partial = X_local @ W_local^T` + cross-rank `all_reduce(Sum)`
  → `Y: [B, out_features]` (replicated). BW: local `dX_local =
  dY @ W_local` (**no collective** — `dY` is already replicated by
  the upstream Column-parallel's FW all-gather), plus local
  `dW_local = dY^T @ X_local`. The Column→Row pairing is the design
  point of Megatron — only one collective per layer-pair.
- **`TensorParallelContext`** — borrow-type holding `&Communicator` +
  `in_features` / `out_features` + cached `rank` / `world_size`.
  Divisibility (`out_features % world_size == 0` for Column,
  `in_features % world_size == 0` for Row) is checked at plan
  construction.
- **Dtypes**: f32 always (via `cublasSgemm`); f16 + bf16 (via
  `cublasGemmEx` with `Compute32F` accumulator + `R_16F` / `R_16BF`
  tags) behind the crate-level `half-crate` cargo feature, which the
  kernel-facade `megatron_tp` feature pulls in.
- **Bias**: API accepts an optional bias arg and **rejects with a
  Tier-2 marker error** if set — Phase 57 is pure composition;
  Tier 2 will compose a `baracuda-kernels` `Affine` step internally.
  Callers can perform bias-add themselves between calls. **For
  RowParallel the bias must be added AFTER the all_reduce** so it
  isn't summed N times (the docstring calls this out).
- **Row-major-via-cuBLAS-column-major trick**: implemented on the
  per-dtype `MegatronGemmScalar::row_major_gemm_{nt,nn,tn}` helpers
  (operand swap + Op flip; same convention as the Phase 30
  GemmPlan→cuBLAS bridge).
- **Single-rank degenerate case**: when `world_size == 1`, the
  `all_gather` / `all_reduce` collectives short-circuit to stream-
  ordered D2D copies and the plan is bit-equivalent to a plain
  `Linear` layer. The two `*_smoke.rs` test files validate this on
  single-GPU dev hardware (smokes are `#[ignore]`-gated pending
  NCCL bring-up).
- **`tests/multi_rank_scaffold.rs`** — `#[ignore]`-gated 2-GPU
  scaffold for future multi-GPU CI validation. Exits cleanly on
  single-GPU dev boxes via `Device::count()` check.

Out of scope for Phase 57 (deferred):

- Async overlap (Hopper TMA + `comm_gemm_overlap`) — sm_89 hardware
  blocked.
- Sequence parallelism — Phase 56's domain (Ring Attention).
- Pipeline parallelism — orchestration-heavy; future phase.
- VocabParallelEmbedding — Megatron-specific; future polish.
- Distributed gradient accumulation — Phase 58 (DistributedAdam ZeRO-1).
- Expert parallelism (MoE) — separate distributed phase.

Algorithmic reference: Shoeybi, Patwary, Puri, LeGresley, Casper,
Catanzaro, "Megatron-LM: Training Multi-Billion Parameter Language
Models Using Model Parallelism", arXiv:1909.08053 (2019). Upstream
[NVIDIA Megatron-LM](https://github.com/NVIDIA/Megatron-LM) is
Apache-2.0; **no source vendored** — kernel primitives are reused
from the rest of the baracuda stack and composed in Rust.

## Phase 52 — NCCL foundation (complete; alpha.57, 2026-05-28)

NCCL foundation (no callers yet) — the distributed-roadmap
prerequisite for Ring Attention, distributed MoE, Megatron TP,
FSDP collectives. Phase 52 only ships the substrate; consumer plans
land in Phase 53+.

- **`baracuda-nccl-sys`** — raw FFI types + 30+ function-pointer
  typedefs + `Nccl` struct with libloading lazy-resolve (candidates
  `libnccl.so.2` / `libnccl.so` on Linux, `nccl.dll` / `libnccl.dll`
  on Windows). **No bindgen, no link-time dep on libnccl** — first
  `nccl()` call returns `LoaderError::LibraryNotFound` on hosts
  without NCCL. `cargo:rerun-if-env-changed=NCCL_ROOT` in build.rs.
- **`baracuda-nccl`** — safe `Communicator` (RAII, `Drop` →
  `ncclCommDestroy`) covering every collective: `all_reduce` /
  `reduce` / `reduce_scatter` / `all_gather` / `broadcast` +
  point-to-point `send` / `recv` + group API + `Communicator::split`
  / `abort` / `finalize` / `get_async_error` / `register` /
  `deregister` (zero-copy collectives) + `NcclMem` allocator +
  `create_pre_mul_sum` custom reduction op (NCCL 2.11+) +
  `last_error` (NCCL 2.13+). Sealed `NcclScalar` trait for
  i8/u8/i32/u32/i64/u64/f32/f64 with optional `half::f16` /
  `half::bf16` behind `half-crate` feature.
- **Spec-compliant API surface (Phase 52 additions)**:
  `Communicator::new_single_gpu(device)` — convenience for the
  single-GPU smoke-test case; `new_with_id(id, world_size, rank)` —
  multi-process / cluster-join path; cached infallible
  `rank() -> i32` + `world_size() -> i32` (was `Result<i32>`,
  technically breaking but only the in-crate test used the old API);
  instance-method `comm.all_reduce(send, recv, op, stream)` and
  `comm.broadcast(buf, root, stream)`; associated-function
  `Communicator::group_start()` / `group_end()`; `NcclReduceOp` /
  `NcclUniqueId` / `NcclDataType` aliases for the spec names;
  `NcclUniqueId::generate()` alias for `UniqueId::new()`.
- **Three smoke test files**: `dtypes_smoke.rs` (10 active tests —
  no NCCL/GPU needed; runs on Windows), `single_gpu_smoke.rs` (7
  ignored tests exercising every collective), `unique_id_smoke.rs`
  (3 ignored tests for `generate()` + byte-cast roundtrip).
  Pre-existing `smoke.rs` (2 ignored tests) updated to call the
  new infallible `rank()` / `world_size()`.

Out of scope for Phase 52 (deferred to Phase 53+):

- Multi-rank correctness validation (needs 2+ GPUs or a process-
  spawning test harness — not available in single-RTX-4070 dev env).
- NCCL plugins (custom transport backends).
- NVSHMEM integration (flagged as awkward in the FlashMoE recon).
- Any kernels using NCCL — first consumer likely Ring Attention.
- Windows physical link — `baracuda-nccl-sys/build.rs` doesn't
  probe; the loader simply fails at first `nccl()` call. Consistent
  with how every other `baracuda-*-sys` crate behaves on hosts
  without the underlying library.

## Phase 58 — DistributedAdam (data-parallel Adam over NCCL; experimental, optimizer state NOT sharded; alpha.57, 2026-05-28)

**Builds on Phase 49 (Adam) + Phase 52 (NCCL).** First consumer plan
on `baracuda-optim` for the distributed-roadmap (Phase 52 was the
substrate; Phase 58 ships the first concrete plan). Pure-Rust
composition — **NO new CUDA kernel**, **NO new `baracuda-kernels-sys`
FFI**. Behind the new `distributed_optim` cargo feature on
`baracuda-optim` (default OFF; pulls `baracuda-nccl` as optional dep).

- **`DistributedAdamStepPlan<T>`** — wraps an inner Phase 49
  [`AdamStepPlan<T>`] + a borrowed `&baracuda_nccl::Communicator`.
  Dtypes: f32 / f16 / bf16 (matching Phase 49). AdamW + classic mode
  (inherited via the wrapped config). Mixed-precision variant
  (`step_with_f32_state`) for half-param + f32-moment training.
- **Protocol** (per step; the ZeRO-1 sharding this phase named is not implemented, corrected 2026-11-16):
  1. `all_reduce(grads, Sum, in-place)` across all ranks.
  2. Local Adam step over the full (param, grad, exp_avg, exp_avg_sq)
     tuples — uses the inner Phase 49 plan unchanged, which compares the
     moment sizes with the params', so the moments are not sharded.

- **Open items, tracked 2026-11-16 (not in the API freeze; the module is experimental):** (1) shard the optimizer state so the plan earns its ZeRO-1 name (the inner plan's size comparison currently forces full-size moments); (2) check the in-place all-gather's send pointer for ranks above 0 (`send == recv + rank * count`; the code passes the buffer start); (3) remove the `&DeviceBuffer` / `&mut DeviceBuffer` aliasing in the all-reduce call (`distributed.rs`, derived through a raw pointer; not run under Miri); (4) run the multi-rank scaffold test on a 2-GPU runner.
  3. `all_gather(updated_params, in-place)` reassembles the full
     updated tensor on every rank.
- **Single-rank degenerate case**: when `world_size == 1` both
  collectives are skipped and the call reduces to
  `AdamStepPlan::step` bit-exactly — gives the smoke test a path
  that runs on the single-RTX-4070 dev box.
- **API signature shape**: both `param_buffers` and `grad_buffers`
  are `&mut [&mut DeviceBuffer<T>]` (the in-place collective targets,
  needing exclusive ownership for NCCL); moment buffers stay on the
  existing `TensorList<T>` shape (not touched by collectives, only
  by the inner Adam launch). The inner TensorLists for params + grads
  are built internally from the &mut slices.
- **NEW `shard_range(n, rank, world_size) -> (offset, len)`** helper
  matching PyTorch's `torch.chunk(t, world_size)` semantics (first
  `n % world_size` ranks get one extra element). Public API; pure-
  Rust unit tests run unconditionally.
- **Constraint**: each tensor's element count must be a multiple of
  `world_size` (ring all_gather symmetry). The per-tensor broadcast
  fallback for ragged shards is future work; in practice model
  weight tensors are almost always dim-aligned for tensor-core
  bucketing.
- **No version bump** — landed on the in-progress alpha.57 cycle
  alongside Phase 49, 50, 52, 53, 54, 55, 57. Consolidation phase
  will bump.

Smoke tests (3 files):

- `distributed_adam_smoke.rs` — single-rank GPU smokes (`#[ignore]`-
  gated, "requires an NVIDIA GPU + working NCCL loader") +
  unconditional `shard_range_public_api_matches_pytorch_chunk` pure-
  Rust test. The `distributed_adam_single_rank_matches_plain_adam`
  case asserts bit-exact equality with `AdamStepPlan::step` for the
  degenerate `world_size == 1` path.
- `distributed_adam_multi_rank_scaffold.rs` — `#[ignore]`-gated
  2-GPU scaffold (`Device::count() < 2` skips with a message). Wires
  the full multi-rank call shape so a future contributor on
  multi-GPU hardware can uncomment the result assertions and
  validate.
- `distributed::tests` (in `src/distributed.rs`) — 4 pure-Rust unit
  tests covering `shard_range` edge cases (even split, uneven split
  per torch.chunk, single rank, empty shard at `rank >= n`). All 4
  green on this run.

## Phase 59a — FA2 FW expansion (complete; alpha.59, 2026-05-29)

**Closes Fuel's "still needs upstream FA2" gap on the forward side.**
Phase 42 shipped a head_dim=128-only Tier-1 FA2 vendor integration.
Phase 59a expands the FW pass to full upstream feature parity so Fuel
can drop its bundled `flash-attention` FW path.

- **Vendored 20 new `.cu` files** in
  `crates/baracuda-kernels-sys/vendor/flash-attention/src/`:
  `flash_fwd_hdim{32,64,96,192,256}_{fp16,bf16}_{,causal}_sm80.cu`
  (5 head_dims × 2 dtypes × 2 causal variants). Source: Dao-AILab
  `flash-attention` tag `v2.8.3` commit `060c9188`. Combined with the
  Phase 42 hdim128 set, the vendor now carries **24 forward `.cu`
  files** covering the full upstream FA2 v2.8.3 head_dim set.
- **Critical correction to the original task spec**: head_dims 160,
  224, and 512 are **NOT supported by upstream FA2 v2.8.3** —
  `flash_fwd_launch_template.h` only instantiates
  `run_mha_fwd_hdim{32,64,96,128,192,256}<T, is_causal>()`. The task
  asked for {32, 64, 96, 160, 192, 224, 256, 512} (8 head_dims = 32
  files); reality is {32, 64, 96, 192, 256} (5 new head_dims = 20
  files). Documented in `vendor/flash-attention/VENDOR.md`.
- **Launcher rewrite** (`kernels/attention/fa2_launcher.cu`):
  runtime `switch (head_dim)` over all 6 supported head_dims; added
  forward declarations for all 24 template instantiations; added
  `_v2` entry points (one per dtype) carrying the Phase 59a feature
  set: ALiBi slopes pointer + batch_stride, sliding window left/right,
  softcap. v1 entry points preserved for backwards compatibility
  (route through the same launcher with extras at disabled defaults).
- **GQA lift**: launcher v1 already accepted distinct `num_heads_k`
  but rejected `!= num_heads`; the gate is loosened to
  `num_heads % num_heads_k == 0` (FA2's `h_h_k_ratio` handles the
  K/V head broadcast in-kernel). No new FFI symbols.
- **API extensions** (`#[non_exhaustive]` + builder per Phase 32):
  `FlashSdpaDescriptor` gained `window_size_left: Option<i32>`,
  `window_size_right: Option<i32>`, `softcap: f32`. New constructor
  `FlashSdpaDescriptor::new(...)` with chainable
  `with_window_size_left`, `with_window_size_right`, `with_softcap`
  setters. `FlashSdpaArgs` gained `alibi_slopes: Option<TensorRef<f32, 2>>`
  (shape `[1, H]` with stride[0]=0 for per-head broadcast or `[B, H]`
  contiguous for per-batch-per-head; layout detected from shape[0]).
- **Heuristic lift**: `should_use_fa2` accepts any FA2-supported
  head_dim (was head_dim==128-only) and GQA-divisible head counts.
  `fa2_is_eligible` follows.
- **Plan-layer routing**: bespoke backend rejects sliding window /
  softcap / ALiBi at `select()` time with `Error::Unsupported`.
  Negative softcap rejected with `Error::InvalidProblem`. The FA2
  path uses the `_v2` FFI symbols and plumbs all Phase 59a params
  through.

**FFI symbol delta**: +4 new symbols (`baracuda_kernels_fa2_sdpa_{f16,bf16}_run_v2`
and the matching `_can_implement_v2`). v1 symbols untouched.

**Source-compat breakage** (acceptable as pre-1.0 hardening):

- `FlashSdpaDescriptor` is now `#[non_exhaustive]` — struct-literal
  callers (~33 callsites across tests + benches + examples) migrated
  to `FlashSdpaDescriptor::new(...)`.
- `FlashSdpaArgs` gained the `alibi_slopes` field — callsites
  (~30 across tests + benches + examples) updated to pass
  `alibi_slopes: None` explicitly.
- Bench files that were already broken (missing `mask: None` from
  Phase 51) were fixed as part of this migration.

**Smoke tests** (4 new files, `#[ignore]`-gated for real GPU +
`--features fa2,sm80`):

- `fa2_hdim_fanout_smoke.rs` — 20 tests covering all 5 new head_dims
  × {fp16, bf16} × {causal, non-causal}. For head_dim ≤ 128 validates
  numerically against the bespoke `FlashSdpaPlan`; for 192/256 the
  bespoke kernel can't run so only finiteness is checked.
- `fa2_gqa_smoke.rs` — Llama-shape GQA (32 query heads, 8 KV heads)
  validated against the bespoke reference path with manually
  broadcast K/V.
- `fa2_alibi_smoke.rs` — per-head broadcast (shape `[1, H]`,
  stride[0]=0) + per-batch-per-head (shape `[B, H]`) layouts; both
  validated for finiteness. Also an unconditional negative test:
  `alibi_slopes` on the bespoke backend must error.
- `fa2_sliding_window_smoke.rs` — `with_window_size_left(Some(128))`
  + causal+sliding combination (Mistral pattern); negative test on
  bespoke.
- `fa2_softcap_smoke.rs` — softcap=30.0 (Gemma-2 default) causal +
  non-causal; negative tests for bespoke + negative softcap value.

Total: 26 new test functions across 4 new test files.

**Hardware**: targeted at RTX 4070 (sm_89). head_dim=256 may pick FA2's
64×64 tile config (vs A100/H100's 128×64) on sm_89 due to SMEM budget;
should fit in the 99 KiB opt-in SMEM. head_dim=512 is NOT vendored
(not in upstream).

## Phase 59b — FA2 BW + varlen (complete; alpha.59, 2026-05-29)

**Closes the Fuel FA2-retirement requirements.** Phase 59a covered FW
expansion; Phase 59b adds the BW pass for the full head_dim set + the
varlen FW/BW path (packed-batch attention with `cu_seqlens_*`). Fuel
can now drop their FA2 vendor entirely.

- **Vendored 24 new BW `.cu` files** in
  `crates/baracuda-kernels-sys/vendor/flash-attention/src/`:
  `flash_bwd_hdim{32,64,96,128,192,256}_{fp16,bf16}_{,causal}_sm80.cu`
  (mirrors the Phase 59a FW set 1:1). Source: FA2 v2.8.3, same
  commit `060c9188`.
- **Vendored 3 new BW headers**: `flash_bwd_kernel.h`,
  `flash_bwd_launch_template.h`, `flash_bwd_preprocess_kernel.h`.
  No new utility headers required — BW reuses FW's algorithm pieces.
- **Critical pre-flight finding**: **varlen has NO separate .cu file
  family** upstream. FA2 v2.8.3 dispatches varlen via a runtime
  `params.cu_seqlens_q != nullptr` check inside the existing FW/BW
  launch templates. The same `run_mha_{fwd,bwd}_<T, hdim, is_causal>`
  instantiations serve dense and varlen callers; only the param
  setup differs (zero batch_stride, packed row_stride, set
  `unpadded_lse=true` for varlen). Phase 59b plumbs this through
  new launcher TUs, not new vendor .cu files.
- **New launcher TUs** in `crates/baracuda-kernels-sys/kernels/attention/`:
  - `fa2_backward_launcher.cu` — BW dispatch for the 6 head_dims;
    populates `Flash_bwd_params` for dense + varlen paths; allocates
    dQ/dK/dV outputs + dQaccum / dsoftmax_d scratch from a single
    caller-supplied workspace (zero-filled via `cudaMemsetAsync`
    before launch).
  - `fa2_varlen_launcher.cu` — varlen FW with packed Q/K/V/O strides;
    `unpadded_lse=true`.
- **FFI symbol delta**: 12 new symbols (BW dense × 2 dtypes ×
  {`_run`, `_can_implement`} + workspace_size; varlen FW × 2 dtypes
  × {`_run`, `_can_implement`} + lse_size; varlen BW × 2 dtypes ×
  {`_run`, `_can_implement`} + workspace_size).
- **API additions**:
  - `FlashSdpaBackwardDescriptor` is now `#[non_exhaustive]` with
    `::new(...)` + chainable `with_window_size_left/right/with_softcap`
    setters (mirrors Phase 59a's FW descriptor pattern).
  - `FlashSdpaBackwardArgs` gained `lse_f32: Option<TensorRef<f32, 3>>`
    (REQUIRED on FA2 backend — FA2 stores LSE in f32 regardless of
    operand dtype) and `alibi_slopes: Option<TensorRef<f32, 2>>`.
    Bespoke-path fields untouched; bespoke callers pass
    `lse_f32: None, alibi_slopes: None`.
  - `FlashSdpaBackwardPlan` gained a `BackendChoice::FlashAttentionV2`
    arm. Routing heuristic: FA2 whenever eligible (f16/bf16 +
    head_dim in the FA2 set + GQA divisibility); override via
    `PlanPreference::prefer_backend`.
  - NEW `FlashSdpaVarlenPlan` / `FlashSdpaVarlenBackwardPlan` plan
    families with matching `FlashSdpaVarlenDescriptor` and args
    bundles. f16 / bf16 only; FA2-exclusive.
- **BW workspace contract**: `dq_accum + dsoftmax_d` packed
  back-to-back, sizes returned by
  `baracuda_kernels_fa2_sdpa_backward_workspace_size(b, h, sq, d)`.
  Launcher zero-fills via `cudaMemsetAsync` so callers don't have
  to pre-zero. Determinism: NOT bit-stable (FA2 uses atomicAdd
  into dq_accum); precision SKU honestly tags this as non-deterministic.
- **Source-compat breakage** (acceptable as pre-1.0 hardening):
  `FlashSdpaBackwardDescriptor` is now `#[non_exhaustive]` — 3
  callsites in `flash_sdpa_backward_smoke.rs` migrated to
  `::new(...)`. `FlashSdpaBackwardArgs` gained 2 new optional
  fields — same 3 callsites updated to pass `None` explicitly.

**Smoke tests** (2 new files, `#[ignore]`-gated for real GPU +
`--features fa2,sm80`):

- `fa2_backward_smoke.rs` — 12 tests:
  workspace_size sanity (FA2 vs bespoke), eligibility (f32 →
  bespoke, unsupported head_dim → bespoke), and end-to-end BW
  execution for d ∈ {64, 128, 192, 256} × {f16, bf16} × {causal,
  non-causal}. Asserts non-zero dQ rather than vs-bespoke numeric
  comparison (FA2 BW uses atomicAdd, so non-deterministic; would
  need a wide tolerance to compare).
- `fa2_varlen_smoke.rs` — 5 tests:
  plan-selection sanity, `lse_size` formula, varlen FW (3 sequences
  of lengths {30, 70, 40}), varlen BW (2 sequences with causal
  mask), and varlen × GQA combo (H=4, H_k=2, bf16, head_dim=128).

**Hardware**: RTX 4070 (sm_89). The BW kernels are the heaviest
templates in the FA2 vendor — first compile takes ~20 minutes for
the 24 BW .cu instantiations. Subsequent rebuilds are incremental.

**Out of scope** (intentional):

- FA3 / Hopper sm_90a — hardware-blocked on RTX 4070.
- head_dim ∉ {32, 64, 96, 128, 192, 256} — upstream limitation.
- Paged-KV variants — Phase 46's FlashInfer cherry-pick is the
  planned home for paged attention.
- Split-KV by sequence-length (separate kernel family from
  regular split-by-batch) — defer unless Fuel asks.

Out of scope (Phase 58 → future):

- **ZeRO-2** (gradient sharding) — needs a `reduce_scatter` in step 1
  plus custom gradient accumulators; deeper FW/BW integration. Future
  phase.
- **ZeRO-3** (parameter sharding during FW/BW) — needs major plumbing
  in the autograd graph; not on a near-term roadmap.
- **DistributedLamb / DistributedSGD** — same composition pattern;
  add when concrete demand surfaces.
- **CPU-offload optimizer state** — separate concern.
- **8-bit distributed optimizer state** — combines with the
  bitsandbytes 8-bit Adam path; future phase.
- **Async gradient overlap** — Hopper-specific (TMA + `comm_gemm_overlap`
  territory); hardware-blocked on the current single-RTX-4070 dev
  environment.
- **Per-tensor broadcast fallback for ragged shards** (tensors where
  `n % world_size != 0`) — Tier 2 follow-up.
- **Multi-rank correctness validation** — needs 2+ GPUs or a
  process-spawning harness. Scaffold is in place
  (`distributed_adam_multi_rank_scaffold.rs`); validation deferred.

## Phase 49 — Apex optimizer subset (complete; alpha.57, 2026-05-28)

**Deliberate scope expansion — training-framework-adjacent.**
baracuda's main facade (`baracuda-kernels`) ships zero optimizers —
it's a kernel substrate, not a training framework. Phase 49 added
the sibling crate `baracuda-optim` (~600 LOC Rust + ~750 LOC CUDA)
hosting Adam / LAMB / SGD plans built on the **`multi_tensor_apply`
idiom** vendored from NVIDIA Apex (BSD-3-Clause).

The crate boundary is deliberate: inference-only consumers (e.g.
Fuel) don't pay the FFI surface cost because they simply don't depend
on `baracuda-optim`. The `optim` cargo feature on `baracuda-kernels`
re-exports the plans into the unified facade (under
`baracuda_kernels::optim`) when a downstream wants the training
surface.

- **Vendored sources** (under `crates/baracuda-optim/vendor/apex/`):
  `multi_tensor_apply.cuh` (launch scaffold + `TensorListMetadata<N>`
  pack — replaces Apex's PyTorch-tied `multi_tensor_apply<T>`
  host-side launcher with a baracuda C-ABI shim), `multi_tensor_adam.cuh`,
  `multi_tensor_lamb.cuh`, `multi_tensor_sgd.cuh`. PyTorch ATen
  frontends (`*_frontend.cpp`) stripped — the shim takes raw device
  pointer arrays directly.
- **C-ABI shim** at `crates/baracuda-optim/csrc/baracuda_optim_shim.cu`
  (~470 LOC) hosts the kernel launchers + multi-launch chunking loop
  (Apex caps `MAX_TENSORS_PER_LAUNCH = 110` and
  `MAX_BLOCKS_PER_LAUNCH = 320` per launch; the shim transparently
  splits larger problems into back-to-back launches).
- **Plans** (in `crates/baracuda-optim/src/lib.rs`):
  - `AdamStepPlan<T>` — f32 / f16 / bf16 params + grads with f32
    moments. AdamW mode flag toggles between classic Adam (L2 fold-
    in) and decoupled weight decay.
  - `LambStepPlan` — f32 only. Two-stage: stage 1 fuses Adam update
    + per-tensor L2-norm-via-atomicAdd; sqrt-in-place launch
    between stages; stage 2 reads norms, computes trust_ratio =
    `||w||/||u||`, applies weight update.
  - `SgdStepPlan<T>` — f32 / f16 / bf16 params + grads with f32
    momentum. Momentum + Nesterov + weight decay + Apex's
    `weight_decay_after_momentum` flag + GradScaler-style grad_scale.
- **TensorList**: opaque handle wrapping per-tensor device pointers +
  sizes. Built from `&[&DeviceBuffer<T>]`; cheaply staged into the
  Apex `TensorListMetadata<N>` pack inside each launch.
- **MultiTensorApplyContext**: read-once geometry constants
  (`chunk_size`, `max_tensors_per_launch`, `max_blocks_per_launch`).
- **Smoke tests** (4 files, 6 GPU tests, all green on RTX 4070):
  - `adam_smoke.rs` — single-step Adam over multiple tensors of
    varying shapes vs CPU reference. AdamW mode tested.
  - `sgd_smoke.rs` — momentum + Nesterov + weight decay vs CPU ref.
  - `lamb_smoke.rs` — single-step LAMB; max-abs-err vs CPU ref =
    4.77e-7 (relaxed 5e-4 tolerance documents the `atomicAdd` L2-norm
    race the LAMB algorithm is provably robust to).
  - `multi_tensor_dispatch_smoke.rs` — perf test validating the
    value prop: **41.07× speedup** at 1000-tensor multi-tensor Adam
    (0.173 ms) vs 1000 individual Adam launches (7.096 ms).

Documented LAMB edge cases (preserved from Apex):
- `||w|| == 0` or `||u|| == 0` ⇒ `trust_ratio = 1.0` (vanilla Adam
  fallback). Triggers on freshly-initialized and zero-gradient layers.
- atomicAdd L2-norm race produces 1-2-ulp deltas across launches;
  LAMB is documented-robust.
- Bias-correction disabled = caller pre-scales `lr` (Apex convention).

Out of scope for Phase 49 (future):

- **AdamW, AdaFactor, Sophia, Lion** — future additions; foundation
  in place. Each is a ~150-LOC functor + Rust plan exercise on top
  of `multi_tensor_apply`.
- **8-bit optimizer state** (bitsandbytes) — separate phase (Tier 4
  of the mainstream-techniques roadmap).
- **ZeRO-style sharded optimizer / DistributedAdam** — needs NCCL
  (now available from Phase 52, but consumer plans deferred).
- **LAMB f16/bf16** — Phase 49 ships f32-only LAMB; mixed-precision
  LAMB is a follow-up.

## Comprehensive CUDA parser and kernel-layer emitter (scheduled; the 2026-10-28 hold is superseded, see the rulings below)

**Rulings that lift the 2026-10-28 hold on new CUDA parser/emitter features** (relayed by the PM in [TASK] `baracuda-cuda-lowering-and-publish`, 2026-11-14; the quoted fragments are the PM's, not re-read at their source here):
- CireSnave 2026-11-12: *"Unpopped first, then its parsers/emitters"* (owners); Unpopped's cross-GPU kernels block Fuel and Lightbulb.
- CireSnave 2026-10-25: *"Baracuda is comprehensive by design"*.
- Board 434, CireSnave: *"434: C."* NVIDIA targets (Baracuda) may lower `AsyncWait`, `CopyAsync`, `AsyncCommit` and `Collective` (the reasoning is in the private records); non-NVIDIA targets decline by name.

**Kernel-layer emitter (row U20, ours), staged (PM approved 2026-11-14).** Measured at `origin/main` `c6a598e5` against Unpopped 0.45.12: `baracuda-cuda-emit` has 0 `lower_kernel` and 0 `KernelFn` references (`unpopped-cpu-c` 0.45.12 implements `Backend::lower_kernel`, `kernel.rs:669`), so `Cuda` returns the typed `UnsupportedKernel` for every kernel-layer function. The four flagged statements therefore need a `Cuda::lower_kernel`, not four match arms. Three PRs, each docs + tests, everything not yet taught declined by name (`UnsupportedKernel`, never an approximation):
1. `Cuda::lower_kernel` skeleton: `check_kernel`, signature, parameters, the launch frame; every statement declined by name.
2. The memory and control subset (loads, stores, locals, `if`/`for`, barriers); the rest still declined.
3. The four flagged statements for CUDA, with a test that a non-NVIDIA target still declines each by name.

**KISS 0.16.0 window-op attributes (PM [NOTICE] `kiss-0.16.0-opattrs-breaking`, 2026-11-14): no change needed in the Baracuda lowering today.** KISS#811 split `padding` into `padding_lo` + `padding_hi` for `avg_pool` / `max_pool` / `im2col`. Measured at `origin/main` `c6a598e5`: 0 hits for `padding_lo` / `padding_hi` in `baracuda-cuda-emit`, `-seam`, `-parse` and `-cuda-vocab`; the seam reads `fireline_grammar::OpAttrs` only to hash `region_key()` and drops the attributes in its converter (`baracuda-cuda-seam/src/lib.rs:154`), and `tools/kiss-ref-diff` has no `padding` hit. The CUDA window lowering (`cuda.rs`, "Increment 7 WINDOW", `:5848-5872`) does not read KISS attributes at all: it reads Unpopped's `Schedule` window fields, which already carry `pad_lo` and `pad_hi` and the tap `p = o*stride - pad_lo + kk*dilation`; `Access::Im2Col` / `Schedule::Im2Col` come from Unpopped's IR (symmetric-only, a scheduled Unpopped gap). Revisit when `fireline-grammar` adopts the KISS 0.16 `OpAttrs`: the exhaustive `OpAttrs { .. }` destructure in the seam test (`lib.rs:1043`) will then fail to compile and must be updated.

CireSnave 2026-11-11, verbatim: *"If the CUDA parser is not comprehensive, Baracuda still has work to do to make it comprehensively cover everything CUDA can do."*

Measured at `origin/main` `059d3d88` against Unpopped 0.43.2: `baracuda-cuda-parse` is a grammar binding plus a ten-word residue list that **refuses** `__shared__`, `atomicAdd`, `atomicCAS`, `__syncthreads`, `cublas`, `cudnn`, `printf`, `asm`, `cp.async`, `__shfl`; the shared walkers lift idioms (elementwise, reduction, scan), and there is **no CST -> `KernelFn` lift of a hand-written body**. Evidence, IR status, the six IR gaps (G1-G6) and the suggested order are in `docs/planning/cuda-parser-coverage.md`. First target: the vendored FlashInfer paged decode (`crates/baracuda-kernels-sys/vendor/flashinfer/include/flashinfer/attention/decode.cuh`), checked by `crates/baracuda-flashinfer/tests/paged_decode_vs_reference.rs`.

Owner: *U* = Unpopped (neutral IR and walker), *B* = Baracuda (`baracuda-cuda-parse`, `baracuda-cuda-emit` spelling, device tests). Sizes are estimates. Dependency order.

| id | construct family | owner / size | existing test that will show it |
|---|---|---|---|
| P1 | shared memory and barriers (`__shared__`, `extern __shared__`, `__syncthreads`, `__syncwarp`) | B S + U M | `baracuda-cuda-parse/tests/convert.rs::cuda_refuses_residue` (flips for `__shared__`); `__syncthreads` has no test yet |
| P2 | warp shuffles, votes, reductions (`__shfl_*_sync`, `__ballot_sync`, `__reduce_*_sync`) | B S + U M | none asserts `__shfl`; emit side: `baracuda-cuda-emit/tests/contract.rs::scan_advertises_a_recipe_carrying_contract` |
| P3 | atomics and fences (int now; FP atomics need IR gap G4) | B S + U M | none asserts `atomicAdd`/`atomicCAS` |
| P4 | `cp.async` and pipelines (needs G3 pointer values, G5 async-copy statement) | U L + B M | none; first consumer is the paged decode (`decode.cuh`: 33 matches) |
| P5 | inline PTX / `asm` (lift direction) | B M + U S | `baracuda-cuda-emit/tests/extern_ptx.rs::popc_b32_matches_its_reference`, `::fma_rn_f32_matches_its_reference` (emit direction today) |
| P6 | cooperative groups (`cg::this_thread_block`, `.sync()`, `tiled_partition`, `cg::reduce`); not in the residue list, so first make it refuse | B M + U S | none; `decode.cuh` has 18 `.sync()` calls |
| P7 | templates, `constexpr`, `if constexpr`, struct params, `__grid_constant__` (G2) | U L + B M | `baracuda-cuda-emit/tests/new_node_declines.rs::integer_and_packed_nodes_are_typed_declines_and_a_plain_body_still_emits` (the decline contract) |
| P8 | launch bounds and attributes (`__launch_bounds__`, `__maxnreg__`, `__restrict__`, `__cluster_dims__`; G1 expression-valued grid) | B S + U S | none; Unpopped#335 `KernelInterface` carries the fields |
| P9 | texture and surface (G6: no IR memory space) | U L + B M | none; decline test goes in `new_node_declines.rs` |
| P10 | tensor-core `mma`/`wmma`/`ldmatrix` (arrives as asm, needs P5) | B L + U M | none for lift; target is FlashInfer prefill (`mma.cuh`, `prefill.cuh`) |
| P11 | the body lift itself (CST -> `KernelFn`: statements, indexing, builtins, typed declines; needs G3) | U XL + B L | `baracuda-cuda-emit/tests/lift.rs` (2) and `baracuda-cuda-parse/tests/convert.rs` (14); goal: lift the paged-decode instantiation, re-emit, pass `paged_decode_vs_reference.rs` |

Unpopped IR gaps these rows wait on: G1 expression-valued launch grid, G2 struct-typed scalar params, G3 pointer values, G4 FP element atomics, G5 async-copy statement, G6 texture/surface space (Unpopped's rows, as of 2026-11-12: G3 = U9c, G4 = U12b, G5 = mostly done as CopyAsync/AsyncCommit/AsyncWait with U13 left, G6 = U21, G1 = U22, G2 = U23; `KernelInterface` shipped in 0.45.1; `baracuda-cuda-emit` `lower_kernel` = U20, ours; see the update section of `docs/planning/cuda-parser-coverage.md`) (G1 and G2 named by Unpopped 2026-11-11; G3-G6 found by reading `kernel.rs`/`exec.rs`, each to be confirmed with Unpopped before scheduling).

## Unpopped union asks: the sm_90 / sm_100 emitter and the HIP emitter (ranked 2026-11-25; consumer: Unpopped)

CireSnave 2026-11-25, verbatim (relayed by the PM): *"Unpopped is our highest priority project.  If it needs work in other projects, those projects need to be directed those directions."* The PM ruled the ask is made now, so these rows rank by Unpopped's asks, ahead of non-union work (the 2026-10-28 "no U2-U12 without consumer demand" practice is lifted; CireSnave 2026-11-11, a gap is a row, overrides it). Consumer of every row: Unpopped (about 32 IR rows wait on them: TMA, mbarrier, bulk async, wgmma, tcgen05). Measured at `origin/main` `d9c7e9053` (`baracuda-cuda-emit` 0.56.12): the crate spells `CopyAsync` and `Place::ClusterPeer`; `Wgmma`, `Mbar*`, `CopyBulk`, `MatrixLoad`, `Tcgen05Mma`, `GridDep*` have 0 hits each (pm-kernels' read; not re-counted by this lane). Nothing builds from these rows today. **This dev box is sm_89 (RTX 4070): rows that need Hopper or Blackwell execution are hardware-gated; `ptxas`-only checks (assemble for `sm_90a`/`sm_100a`) need no GPU.** Dependency order is S1, S2, then the rest.

| id | row (one line) | what Baracuda needs from Unpopped | source |
|---|---|---|---|
| S1 | `baracuda-cuda-emit` spells, or refuses by name, every new kernel statement: `MbarInit`/`MbarArrive`/`MbarCompleteTx`/`MbarWait` (wait by phase parity), `CopyBulk` (`cp.async.bulk`, `complete_tx::bytes`), `CopyAsync` with `valid`/`cache`/`l2_prefetch`, `MatrixLoad`/`MatrixStore` (`ldmatrix`/`stmatrix`, `.x1`/`.x2`/`.x4`, `.trans`), `Wgmma`/`WgmmaCommit`/`WgmmaWait` at `Scope::Warpgroup`, `Tcgen05Mma`/`Tcgen05Commit`/`Tcgen05Ld` with `MemorySpace::Tensor`, `BarrierKind::Named` + `NamedArrive`, `GridDepWait`/`GridDepLaunchDependents`, `Place::ClusterPeer` + the `Cluster` barrier scope. **Held (board 502): no new `CopyAsync` cache forms (`.ca`/`.cg`) and no specialisation-constant features until the PM lifts the hold.** | the statements as published in one Unpopped 0.56.x release (S8) | asks 2b.1 |
| S2 | **DONE (checked 2026-12-08: `baracuda-cuda-emit/tests/unlowered_statements.rs` pins the refusal by statement name).** typed refusal that names the statement (never a silent miscompile) for anything S1 has not spelled yet; lands before any spelling so each gap is a visible row | the statement's `Debug` name stable across releases | asks 2b.7 |
| S3 | the emitter DERIVES what the IR does not model: `wgmma` shared-memory descriptors (start address, leading/stride byte offsets, swizzle mode) from the allocation and its layout; tensor-memory alloc/dealloc and CTA-pair mode for `tcgen05`; the mbarrier transaction-byte count from the copy size. Each derivation is documented here so the IR does not duplicate it. **Part done (2026-12-13): the `wgmma` descriptors are derived and the four `wgmma` statements lower (`tests/wgmma.rs`, ptxas `sm_90a`, not run on hardware). Tensor-memory alloc / dealloc shipped with S12a-1. Left: the transaction-byte count, which comes with `CopyBulk` lowering; CTA pairs are not modelled; swizzled layouts are refused.** | allocation layout + swizzle carried on the IR allocation | asks 2b.2 |
| S4 | tensor maps: the shape Baracuda wants is a `__grid_constant__ const CUtensorMap` kernel parameter built host-side with `cuTensorMapEncodeTiled`, with box dimensions and coordinates supplied by the copy statement; order: tiled **load** first, then **store**, then **reduce**, then **multicast**, **gather** last (the PM or Unpopped may reorder) **STATUS 2026-12-13:** first slice built (branch `lane/s4-tensormap`, no PR yet): `CopyTensor` tile load, the plain `arrive.expect_tx`, and `CopyTensorStore` store/reduce with `BulkCommit`/`BulkWait`, with the map as the address of a global `U64` buffer (the IR spells it that way, not a kernel parameter); `ptxas -arch=sm_90a` accepts ranks 1 to 5; runtime unverified. Takes `fireline-synth` 0.23.0 and `fishstringer-slang` 0.30.0. | a descriptor operand kind with box + coordinates (Unpopped ROADMAP U8c) | asks 2b.3 |
| S5 | **First slice built 2026-12-13 (branch `lane/s5-interface`):** a launch-sized `Shared` array lowers to `extern __shared__` (one per kernel; run on sm_89). `__launch_bounds__` was already emitted. unpopped 0.128.1 has no IR input for a register cap, a minimum block count or cooperative launch, so there is nothing to emit or report for `max_regs`; a cluster launch (`__cluster_dims__`) is still refused. carry `KernelInterface` out as kernel attributes (`__launch_bounds__`, cooperative, dynamic shared-memory opt-in, `__cluster_dims__`, register cap) and report the `max_regs` the kernel compiled with back to Unpopped | the fields (Unpopped#335) and a place to return `max_regs` | asks 2b.4 |
| S6 | run emitted code under `ptxas` (and on hardware where we have it) and report every disagreement with Unpopped's oracle on mbarrier phase/parity, the `stmatrix` row rule, and `wgmma`/`tcgen05` fragment layouts as a finding to Unpopped; this is also the "second independent lane-table source" (asks 2c). `ptxas` for `sm_90a`/`sm_100a` runs on this box; execution needs Hopper/Blackwell hardware (none here) | the oracle's stated semantics per statement | asks 2b.5, 2c |
| S7 | ONE command that runs an Unpopped conformance kernel through the emitter and compares it with the oracle, so a new statement lands with a spelling and a test on both sides | a conformance-kernel set and the oracle's expected values | asks 2b.6. SHIPPED (first slice): `cargo gpu-test -p baracuda-cuda-emit --features nvrtc,device-tests --test conformance` runs `unpopped::launch_cases` (11 cases) through the emitter and compares every buffer with the oracle (`BARACUDA_CONFORMANCE_CASE` picks one); it needed the exactly rounded float `Unary` nodes, now lowered. The corpus holds elementwise kernels only and grows in unpopped; a statement outside it is checked with the same runner. |
| S8 | version coupling: `baracuda-cuda-emit`/`-parse`/`-seam` keep Unpopped's MAJOR.MINOR (0.56 now; CireSnave's one-version exception); breaking IR statements batch into one Unpopped release so the emitter breaks once | batched breaking IR releases | asks 2b.8 |
| S9 | `setmaxnreg` (CUDA 15, 79): record only; the emitter spells it with the Hopper `Wgmma` set, as an `asm` statement until the IR names it | whether it becomes a named statement or stays an `ExternCall` | asks, CUDA 15/79 |
| S10 | target registry (ThunderKittens 58, CUTLASS 96): Baracuda supplies the capability set per target it emits (`sm_90a`, `sm_100a`, Rubin when public); **Unpopped writes the entries in `unpopped-vocab`'s `target.rs`** (its crate), so the registry has one writer **Done on our side (merged, #532):** the sets are in `docs/unpopped-ask-cuda-target-capabilities.md`. `target.rs` holds no per-target entries, so the ask is for `capset.rs` `CapabilitySet` facts; Rubin is not emitted. | Unpopped to add Hopper/Blackwell/Rubin entries from Baracuda's capability sets | asks 1c |
| S11 | vector-as-one-access (U15, 8 parked rows: CUDA 59, CuTe 20/48, CUTLASS 83, Mojo 52-54, ThunderKittens 55): **Baracuda does want it, later, not first**: 71 `float4`/`uint4`/`int4` hits in 5 files of the vendored FlashInfer headers (`git grep -cE`, `origin/main` `d9c7e9053`) are 128-bit accesses a lowering would need to keep as one access; this stays held until the PM rules to revive | the packed-vector lowering | asks 2d |
| S12 | **lower the `tcgen05` family in `baracuda-cuda-emit` together, as one slice** (union standard: what the kernel language can do the IR carries and the backend that can do it should too; CireSnave 2026-11-11 via pm-kernels 2026-11-26). Statements (unpopped 0.58.0): `Tcgen05Alloc`, `Tcgen05RelinquishPermit`, `Tcgen05Mma`, `Tcgen05Ld`, `Tcgen05Commit`, `Tcgen05Dealloc`. DEFERRED, not refused for good: the 0.58 rebuild (the `unpopped-058` branch) names each and refuses it because alloc/dealloc need a tensor-memory allocation the emitter does not yet lower and nothing else we lower consumes it; lowering one alone would be untestable. Slice scope: the tensor-memory allocation (a `__shared__ uint32_t` address slot written by `tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32`, issued by one warp), the instruction descriptor for `Tcgen05Mma` (`m`, `d_lane`, `b_ty`, negate bits, 8-bit canonical layouts), `Tcgen05Ld`, `Tcgen05Commit` (an mbarrier arrive; NVIDIA emitters only), the permit and dealloc. Validation: the emitted source compiled with nvcc 13.3 for `sm_100a` (accepted without a device: a probe of alloc / relinquish_alloc_permit / dealloc built a cubin, 2026-11-26) and the ptxas result reported per statement; RUNTIME UNVERIFIED on hardware (no sm_100 device on the lane's box, an RTX 4070 / sm_89), no claim beyond what ptxas accepted; the same probe is refused for `sm_89` ("Instruction 'tcgen05.alloc' not supported on .target 'sm_89'"), so any test of the lowered text is gated on the target, never `#[ignore]`d. Depends on: S1-S4 order as ranked; unpopped 0.58.0 published (done). Consumer: Unpopped union rows S1-S5, Fuel sm_100 kernels. SPLIT by the PTX read (pm-kernels 2026-11-27; the PM scoped the hold; PTX ISA 9.5 public PDF read locally, section and page cited, no text copied beyond short identifiers). (b) HELD, not built: `tcgen05.commit` with `.multicast::cluster` and a `ctaMask` operand (9.7.18.12.1, p.851); `mbarrier.arrive` with an explicit `count` operand and/or a `ctaMask` (9.7.15.16.16, p.489); `mbarrier.expect_tx` with `.multicast::cluster::32b` and a `ctaMask` (9.7.15.16.14): there the arriving thread names CTAs or sets an arrive count. (a) UNHELD and unblocked, one row at a time under the other holds: the IR statements as they exist. `tcgen05.alloc` / `.dealloc` / `.relinquish_alloc_permit` with `.cta_group::1` (9.7.18.7.1, pp.742-743; the `.cta_group` qualifier is fixed in the instruction text, one value per kernel), `tcgen05.mma`, `tcgen05.ld` / `.st` / `.wait` / `.fence` (`.sync.aligned` is the whole warp, no operand), `tcgen05.cp` (its `.multicast` names the warp slices that receive copied data: data movement), `tcgen05.shift`, `mbarrier.init` (the initializing thread sets the count, 9.7.15.16.12, p.482), `mbarrier.try_wait` / `test_wait`, a plain `mbarrier.arrive` (default count, no `ctaMask`), and `Tcgen05Commit` as the IR spells it (one `bar`, no multicast, no mask: the plain `tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [bar]`). Slices of (a), each validated by ptxas for `sm_100a` only and RUNTIME UNVERIFIED: S12a-1 `Tensor` and `Private` allocations plus alloc / relinquish / dealloc; S12a-2 the mbarrier statements this emitter does not lower (init, plain arrive, wait; none of them is among the statements lowered at origin/main 2ad00ee9, the lowered set being Let, Assign, Load, Store, If, For, While, CopyAsync, AsyncCommit, AsyncWait, Collective, Break, Continue, Return, Barrier, ProxyFence); S12a-3 `Tcgen05Commit`; S12a-4 `Tcgen05Ld` (32x32b) with `tcgen05.wait::ld`; S12a-5 `Tcgen05Mma`, which needs the instruction and shared-memory descriptors (PTX ISA 9.5 9.7.18.4.2 and 9.7.18.4.1), NOT yet read. STATUS: S12a-1 SHIPPED (alpha.230, #473: `Tensor` allocation as an address word, `Tcgen05Alloc` / `RelinquishPermit` / `Dealloc`, ptxas-checked for `sm_100a`, runtime unverified). S12a-2 SHIPPED in the PR that carries this edit: `MbarInit`, `MbarArrive` without a transaction count and `MbarWait` lower to the plain sm_80 spellings (`mbarrier.init`, `mbarrier.arrive`, a `mbarrier.test_wait.parity` loop) and, unlike the tcgen05 statements, RUN on the lane's RTX 4070: a kernel (warp 0 runs a 20000-step dependent chain, stores its final value and arrives; warp 1 waits and reads it) matches the oracle and the spec on the device over 20 launches through `gpu-run`; two mutants fail it (the wait that does not loop: device != spec; an init count of 1: the launch fails), and two weaker designs were found NOT to catch the no-wait mutant (a handshake through the same waits, and a spin whose result the compiler could drop or move after the arrival), which is why the data is the chain's final value. `MbarArrive` with a transaction count (`arrive.expect_tx`) and `MbarCompleteTx` are refused by name, not built, pending the PM's reading of S12 (b). S12a-3 SHIPPED in the PR that carries this edit (stacked on S12a-2): `Tcgen05Commit` as the IR spells it (one `bar`, no multicast, no mask) lowers to `tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [bar]` on the `Shared` I64 barrier; NVRTC for `sm_100a` and `ptxas -arch=sm_100a` accept an alloc / barrier init / commit / relinquish / dealloc kernel (a corrupted mnemonic is rejected by ptxas, "Unknown field '.cta_group::1'"); runtime UNVERIFIED (no sm_100 device); the multicast form with a `ctaMask` is HELD and not built (a test asserts no `multicast` or `ctaMask` in the source). S12a-4 SHIPPED in the PR that carries this edit: a `Private` allocation is a per-thread register array (`pv<i>`), a subgroup launch is lowered when its range contains 32 on whole warps (a cluster or multi-device launch is still refused), and `Tcgen05Ld` (32x32b, 1 to 128 columns, a power of two) lowers to `tcgen05.ld.sync.aligned.32x32b.x<N>.b32` plus `tcgen05.wait::ld.sync.aligned` with the lane quadrant `32 * (warp % 4)` in bits 31:16 of the address (PTX ISA 9.5 9.7.18.8.3); NVRTC for `sm_100a` and `ptxas -arch=sm_100a` accept 1, 4, 32 and 128 columns (a corrupted shape qualifier is rejected by ptxas, "Parsing error near '.x1'"); runtime UNVERIFIED (no sm_100 device). S12a-5 SHIPPED in the PR that carries this edit: `Tcgen05Mma` lowers to `tcgen05.mma.cta_group::1.kind::f16` for K-major unswizzled `Canonical` operands of `F16`/`Bf16`, an `F32` accumulator, `m = 128`, `n` a multiple of 16 (descriptors read from PTX ISA 9.5 9.7.18.4.1 and 9.7.18.4.2); `m = 64`, an `F16` accumulator, MN-major, swizzles and mixed `B` are refused by name; NVRTC for `sm_100a` and `ptxas -arch=sm_100a` accept n = 16, 64 and 256; runtime UNVERIFIED (no sm_100 device). NEXT: the swizzled and `m = 64` forms once the IR carries them (the checker refuses a swizzle today). |
| S13 | **`baracuda-cuda-emit` warp collectives still refused by name (CIRESNAVE-EXPECTATIONS 6.21: CUDA can do these, so refuse only until this row ships)** (emitter coverage, found by the unpopped 0.58.4 exclusive-scan rows 2026-11-26; pm-kernels). Lowered today: `Reduce`/`Scan` (inclusive, and exclusive) for `Sum`/`And`/`Or`/`Xor` and for integer `Max`/`Min` (exclusive integer Max/Min lane 0 = the type's least/greatest value, checked on the device against the oracle: i32/i64/u32, two warps). Refused by name, with the reason: (1) FLOAT `Max`/`Min` collective (reduce, inclusive and exclusive scan): the refusal says its NaN behaviour is not pinned down. Rule to implement (11-26 Q12 ruling, oracle `kernel_collective.rs`): NaN-propagating fold (a NaN anywhere in the fold gives NaN, as the reductions do), exclusive lane 0 = `-inf` for Max and `+inf` for Min; half types need the CUDA spelling of the type first (the emitter's table has f32/f64 only). (2) `Prod` collective (reduce and scan, inclusive and exclusive): no `Prod` fold is spelled; exclusive lane 0 = 1 (1.0 on a float; wrapping integer multiply). Both fold sites are one function (`fold` in `collective`), so the row is that function plus the identity table, plus a device test per type against `unpopped::oracle::kernel_launch::run_launch_with_subgroup` like `tests/exclusive_scans.rs`. HALF TYPES (2026-12-05): SHIPPED with unpopped 0.75.2: `F16` / `Bf16` shuffle, broadcast, reduce and scan (`Sum`, `Prod`, `Max`, `Min`), checked on the device against the oracle (`tests/half_values.rs`). Not covered by this row: block/cluster-scope collectives, `CollectiveTuple`, `ReduceWith`/`ScanWith` (user combine, no exclusive form by design). SHIPPED in the PR that carries this edit (pm-kernels ruling 2026-11-27, PM agreed): float `Max` / `Min` collectives (reduce, inclusive and exclusive scan) lower with a per-lane NaN-propagating fold (a NaN operand is the result, else the larger or smaller; NO vote, no extra collective; signed zeros not pinned: `-0.0` and `+0.0` compare equal, PM ruling B) and lane 0 = `-inf` / `+inf` by bit pattern; `Prod` lowers for f32, f64 and i32, i64, u32 (wrapping through the unsigned type on a signed integer) with identity 1. (Half types followed with unpopped 0.75.2, above.) Measured on the device (RTX 4070, sm_89, through `gpu-run`): 7104 lane results, every one equal across the device, `unpopped::oracle::kernel_launch::run_launch_with_subgroup` and a hand fold, for f32/f64 x Max/Min/Prod and i32/i64/u32 `Prod`, each as inclusive scan, exclusive scan and reduce, on NaN-in-each-warp, infinity, ascending, descending, all-equal and wrapping-integer data (floating `Prod` data are powers of two and signs, so the fold order cannot change a value); two mutants fail it (the NaN test removed from the float fold; the `Prod` identity 0). |
| S14 | **`baracuda-cuda-emit` declines the 7 KISS 0.24.0 element rows by name; CUDA can lower some of them (CIRESNAVE-EXPECTATIONS 6.21: refuse only until this row ships)** (found by unpopped 0.60.1, `ElementKind` gains `F128 I128 U128 I256 U256 F8E3M4 F8UE4M3` and the checker refuses a kernel that declares one with `KernelError::DtypeNotComputed { dtype }`; take-060, pm-kernels 2026-11-26). Today the checker refuses all 7 before the emitter's own CUDA table is consulted, so each is declined by name (test `the_seven_new_element_rows_are_each_declined_by_name`). Measured on NVRTC 13.3 (sm_89, `nvrtc64_130_0`): `__int128` / `unsigned __int128` COMPILE in device code ONLY with `--device-int128` (without it: "128-bit integer type is only supported in Linux with the --device-int128 flag in NVRTC"), so `I128`/`U128` can lower once the compile options carry the flag and unpopped computes them; `__float128` and `_Float128` do NOT compile (unknown type) so `F128` needs a software two-limb implementation; `__nv_fp8_e4m3` and `__nv_fp8_e5m2` compile via `cuda_fp8.h` but `__nv_fp8_e3m4` does NOT exist, so `F8E3M4` is not a CUDA type (storage as a byte plus a software decode, or stay declined) and `F8UE4M3` (unsigned e4m3) has no CUDA spelling either; `I256`/`U256` have no CUDA type (four-limb `ulonglong4` struct plus carry arithmetic). Not measured: nvcc host builds (MSVC host has no `__int128`, so a kernel SIGNATURE using it fails to compile under `nvcc` on Windows; NVRTC is the emitter's path). Done when: `I128`/`U128` lower with a device test against the oracle; the others stay named declines with the reason above. The seam and one-copy gate wait is over (fireline 0.12 and fishstringer 0.11 on unpopped 0.61, taken in alpha.225). HELD (pm-kernels, 2026-11-27; the PM may overrule): do NOT build wide-int (`I128`/`U128`/`I256`/`U256`) CUDA lowering via PTX `add.cc`/`addc.cc`/`madc` carry-flag chains. Nothing is lowered today (`DtypeNotComputed`). |
| S15 | **Flash attention BACKWARD NaN-key divergence from torch: a NaN poison flag in OUR launcher, or a documented divergence (CIRESNAVE-EXPECTATIONS 6.21)** (found by the FA2 backward NaN probe 2026-11-27; pm-kernels accepted). KNOWN DIVERGENCE from the torch convention: with a NaN key, the vendored FlashAttention-2 backward gives all-NaN `dQ` and `dK` (as torch) but `dV` NaN only in the poisoned key's row (64 of 8192 elements), where torch gives NaN for every `dV`. Measured on the device (RTX 4070, sm_89) with f16, d=64, h=1, 128 x 128, non-causal, vendored FA2 v2.8.3 commit `060c9188`; test `fa2_backward_nan` (NaN or +inf query and the finite control match torch, 3 of 3; the NaN-key case is pinned by name, red against the torch expectation first). Cause: READ from vendor `softmax.h` (`sum == 0 || sum != sum` stores `lse = +inf`, so the backward's `exp(s * scale - lse)` is 0 for every finite score), NOT mutant-isolated: a hypothesis until a mutant on that vendored line shows it. The NaN still reaches the caller through `dQ`/`dK`. Same class as the bespoke backward's alpha.210 `dV` fix, but upstream code. Unblocked when a consumer binds the flash backward (Fuel binds none today; lightbulb 0): then add a NaN poison flag in OUR launcher (as Fuel's attention poison flag) or document the divergence, and check the binding against the union vector table. Not built. |
| S16 | **Bespoke flash-attention launch race: `KernelInternal(2001)` (hdim96 fp16) under parallel tests** (device run 45928213378 at main 09d5431d; fix in this PR). `fa2_hdim_fanout_smoke` `fa2_fanout_hdim96_f16_causal` panicked `bespoke run: KernelInternal(2001)` (2000 + `cudaErrorMissingConfiguration`, the launch check after `<<<>>>`). Measured on the box through `gpu-run`, one test per process: alone 0 of 60 fail; the whole binary `--test-threads=1` 0 of 40; default threads 8 of 40 and 9 of 60, 7 of 60 on other clocks, every failure `2001` in an hdim96 f16 test (causal or non-causal). The lock around `cudaFuncSetAttribute` (`set_dynamic_smem_serialized`, Phase 59c) did not cover the launch. Fix: the launchers hold `smem_attr_mutex()` from the set through their own launch (5 sites, `baracuda_flash_sdpa.cuh` and `_sm89.cuh`); fixed binary 0 of 60 at default threads, mean wall 5544 ms against 5697 ms unfixed (no cost seen, launches are asynchronous so the lock spans the enqueue). Isolated by a mutant that moves the launch back outside the lock: 13 of 60 failed with `2001` (unfixed 9 of 60, same clock); the fixed-binary 0 of 60 was taken on an earlier clock, and the fixed binary was overwritten by the mutant build, so a same-clock three-way was not run. Not isolated further: the mechanism (another thread re-setting the attribute of the same kernel between this thread's set and launch) is the reading that fits. A flaky test is never `#[ignore]`d: this one stays on. Done when: a device run of the whole suite with `--no-fail-fast` (alpha.223) shows no `2001`. |
| S17 | **`baracuda-runtime` capture tests failed under the parallel harness: 901 / 906** (device run 45928213378; fixed in alpha.224, #467). `capture_mode_enum_also_works` `cudaError 901` (`StreamCaptureInvalidated`) plus a different victim at 906 (`StreamCaptureImplicit`): `stream_write_value_32`, `graph_exec_update_retargets_output`, `pitched_2d_roundtrip`. Measured: `wave1_smoke` at default threads 3 of 30; `--test-threads=1`, `=2` and the capture test alone 0 of 30 each (the isolation hypothesis held). Cause measured by the fix: the capture ran on a blocking `Stream::new()`; on `Stream::non_blocking()` the old binary failed 9 and 11 of 80 and the fixed 0 of 80 on one clock. A second defect: two host-callback tests shared one static counter (`left: 2 right: 1`, twice in 80), now one counter each. `Stream::capture` documents the hazard. Done when: no 901 or 906 in a whole-suite device run. |
| S18 | **DONE (checked 2026-12-08): the workflow has a per-commit concurrency group, and no push run was cancelled by concurrency from 2026-12-04 to 2026-12-08 (run 47158739567 of 12-03 was cancelled by hand).** History: **`device-tests.yml` starves its own full run: one waiting slot plus an 8-hour job means a merge cancels the only run that reaches the newest workflow** (measured 2026-11-27 from the forge, `gh run list` on `Device tests (self-hosted)`; proposal only, no workflow change in this PR). The workflow has `concurrency: group: device-tests, cancel-in-progress: false` (a started run finishes; only a WAITING run is replaced by a newer waiting one), `timeout-minutes: 720`, triggers push to main, a nightly schedule (`17 3 * * *`) and `workflow_dispatch`. Observed: run 45962778727 (push 8931c8df) started about 08:37Z and was still in progress at 15:15Z; during that time each merge to main created a waiting run that the next merge replaced and cancelled (45975522425, 45970313808, 45977255911, the schedule run 45999948317, and a `workflow_dispatch` run 45976870475 cancelled 2 min after it was created), so no run carrying the `--no-fail-fast` flag (alpha.223) had reached a runner by 15:15Z, and the whole suite had been read once, with 413 ok results that were not the whole suite (run 45928213378, a dispatch that happened to be the waiting run when nothing merged for hours). Options to rank, none built: (1) split the job by crate or binary class into separate workflows or matrix jobs with their own concurrency groups, so a merge replaces only the waiting run of the affected class and a short class (runtime, cublas, driver) finishes in minutes; (2) move the full run to the nightly schedule only, with its own group (`device-tests-full`), and keep push-triggered runs to a fast smoke subset; (3) keep one group but dispatch the full run only when no merge is pending (a policy, not a mechanism). Cost to measure before choosing: the per-step wall times of a finished run (the kernels step alone was 02:27Z to 04:28Z before it stopped on its first failure). Done when: a merge never cancels the only run that carries the current workflow, shown by a run list across a day of merges. |
| S19 | **Device tests refuse to use the GPU outside `gpu-run` (a structural guard, not a resolution)** (pm-kernels TASK 2026-11-27, after two disclosed ungated runs: a plain `cargo test --features device-tests` ran device tests without the machine-wide lock). MECHANISM: `baracuda_driver::init()` calls `test_support::require_gpu_run_lock()` after the driver library has loaded and BEFORE `cuInit`; it panics unless `GPU_RUN_HELD` is `1` (which `scripts/gpu-run.ps1` exports into its child, so every test binary that `cargo gpu-test` or the CI device job launches has it) or `BARACUDA_ALLOW_UNGATED_GPU=1` (a machine with no other user of the GPU, not for lanes). It is compiled only with the `test-support` feature (a dev-dependency), so a production build never has it, and a machine with no CUDA driver library (hosted CI, a laptop without NVIDIA) fails in `init()` before it, so nothing changes there. The refusal does not touch the device. MEASURED (RTX 4070, 2026-11-27): the same test binary (`exclusive_scans`, `device::`): bare, with `GPU_RUN_HELD` unset, 2 of 2 device tests FAIL in 0.00 s with the message naming `gpu-run`; through `gpu-run`, 2 of 2 pass (6.4 s). Test `gpu_run_guard.rs` in `baracuda-driver`: a child test process without the marker is refused and its output names `gpu-run` (negative control, always), and with the marker it gets through `init()` (positive control, only from a parent that itself holds the lock, because from an ungated parent it would be the ungated GPU use being refused); `the_gpu_run_marker_rule` unit-tests the rule. NOT COVERED (open): device tests that never call `baracuda_driver::init` (the cudart-based `baracuda-runtime` tests, 9 files, and any crate whose tests load a CUDA library without a driver context) can still run ungated; closing that needs the same check in `baracuda-runtime`'s own loader (its library code cannot use a dev-dependency, so it needs its own feature or a copy). Also not a defence against a deliberate `GPU_RUN_HELD=1`. **RUNTIME LOADER CLOSED 2026-12-05:** `baracuda-runtime/device-tests` turns on `baracuda-cuda-sys/gpu-run-guard`, which panics in `runtime()` outside `gpu-run`; `tests/gpu_run_guard.rs` (the refusal goes red with the guard call removed; under `cargo gpu-test` on the RTX 4070 the crate ran 56 passed, 0 failed, 1 declared skip). Other crates that load a CUDA library with no driver context were not surveyed. Done when: the runtime loader has the same guard, or every device test crate is shown to reach `init()`. |
| S20 | **BUILT (#501: `gpu-run` v5 keeps the lockfile and log in `%ProgramData%\gpu-run`). Not yet observed: a waiting CI step naming the lane that holds the lock (the done-when).** History: **`gpu-run`'s lockfile and log are per account, so a holder under another account is invisible: put them where every participant can write** (pm-kernels TASK 2026-11-27, from the measurement below; a row, not built). The exclusion is the machine-wide named mutex `Global\gpu-run` (`scripts/gpu-run.ps1`, a protocol constant), and it works across accounts: the CI device job takes it, one test binary at a time (run 45928213378's kernels-step log: `xtask test-gpu: 548 test binaries, the gpu-run lock is taken for ONE at a time`, and at 04:00:05Z, 04:01:05Z, 04:02:05Z `gpu-run: still WAITING 1m/2m/3m for the GPU lock - holder: (lockfile gone)`, the runner waiting on a lane's hold). Only the METADATA lockfile and `gpu-run.log` live in `%TEMP%`, which is per account (the runner is `ghr-baracuda`, `C:\Users\ghr-baracuda\AppData\Local\Temp`, permission-denied to a lane's account), so the runner reports a blank or `(lockfile gone)` holder for a lane's hold, a lane sees a blank holder for CI's, and a lane's `gpu-run.log` has no runner entry at all (none since the runner's step 5 began at 15:42:34Z on 2026-11-27, not even for its driver step that ran). MEASURED (2026-11-27, about 18:40Z): sampling `Global\gpu-run` every 0.25 s for 90 s (354 samples, `Mutex.TryOpenExisting` then `WaitOne(0)`), the mutex never existed, so nobody had it open, not even a waiter, while run 46009378976's step 5 was in progress: not proven, strongly suggests that step was still compiling (unlocked) and that two ungated local runs (about 16:20-16:26:13Z and 18:25:06-18:27:33Z) did not overlap a CI GPU step. PROPOSAL: write the lockfile and `gpu-run.log` to `C:\ProgramData\gpu-run` (created once with an ACL that lets every participant account write: the lanes' interactive account, fuel's lane, `ghr-baracuda`, `ghr-fuel`), so CI shows WHO it waits for and a lane sees CI as the holder; keep the mutex name and the version-skew rule (log the script version, never change the name). A change to `scripts/gpu-run.ps1` and its self-tests (`scripts/test-gpu-run-mutex-acl.ps1`, `test-gpu-run-interleave.ps1`); test with two accounts if a runner account can be used in a scratch run, otherwise state `single-account tested`. SEPARATE, cluster rule (pm-kernels): at most 3 heavy builds at once; run 46009378976's kernels compile took 2h58m and counting against 1h32m for run 45928213378, probably CPU contention from concurrent builds (ours and fuel's), so a lane starting a long build checks the process table for other cargo / rustc / nvcc builds first and waits if it would be the fourth. Consumer: every lane and both runners. Done when: the holder shown by a waiting CI step names the lane that holds the lock. |
| S21 | **The device run's pass count includes tests that did nothing, and some of its coverage is steps that skip for an absent library: say so in the record, then decide a split** (lane baracuda, from reading run 46009378976 at main 42d7bf78, saved in the lane state; proposals (1) and (2) are built in the PR that carries this row, (3) is open). MEASURED (the run's 34 per-step JSON records): `passed` 3299, `failed` 0, `ignored` 0, `skipped_declared` 50. `skipped_declared` is a SUBSET of `passed`, not a separate bucket: `require_optional!` (`crates/baracuda-driver/src/test_support.rs`) records the reason and then `return;`s, so cargo counts that test as passed, and `xtask test-gpu` sums cargo's own `N passed` lines (`xtask/src/main.rs`, no subtraction). So at most 3249 of the 3299 tests exercised anything (an upper bound; the `skips_by_reason` of the 16 records that have skips sum to 50). The 50 by reason: NCCL-related 19 (the `ccl` step 10: `ncclGetUniqueId` 3, single-GPU bring-up 7; Megatron 6: single-rank bring-up 4, 2+ GPUs 2; distributed Adam 3: single-rank bring-up 2, 2+ GPUs 1), TensorRT 7 (C-ABI shim 6, runtime 1), cuDNN 3, cuTENSOR 3, libnvimgcodec 3, libcudf 2, cuVS 2, CV-CUDA 2, nvCOMP 2, NVSHMEM 2, an sm_61 NVRTC (cuda-emit) 2, cuFile 1, cuGraph conditional body 1, `cudaStreamBatchMemOp` 1 (WDDM). Each is a library or hardware this box lacks (the standing `UNVERIFIED-HARDWARE.md` list), and the run's green says nothing about them. PROPOSAL: (1) the job summary and `device-test-results.json` report `passed - skipped_declared` as `exercised`, so a green run reads `3249 exercised, 50 declared skips`; (2) a skip count that RISES between two runs is flagged in the summary (a library that used to be present went missing); (3) the one job took 9h21m of wall clock (13:42:08Z to 23:03:19Z), dominated by the `baracuda-kernels` compile and its 2284 tests (62 min 56 s of test time, 17:30:07Z to 18:33:03Z), so decide whether to split it (driver, emit and seam steps on every merge, the kernels step nightly or per merge batch) with the owner of the `device-tests` concurrency group, because with one `cancel-in-progress: false` slot a merge during a run queues the next. Done when: (1) and (2) are on main (`xtask` tests pin the arithmetic and the rising-skip flag), and the split (3) is either built or declined with a pointer. **(2) was not wired:** no CI step set `BARACUDA_PREVIOUS_RESULTS`, so the flag never fired there; replaced by `BARACUDA_PREVIOUS_RESULTS_DIR`, set by `device-tests.yml` for main. **(3) DECLINED (lane baracuda, 2026-12-07):** there is one runner, so splitting the job adds no capacity, and what made a long run harmful (a later merge cancelling a waiting run) is fixed by the per-commit concurrency group described in `device-tests.yml` (S18); queue depth stays tracked by CI1. |
| S22 | **batched, indexed MMVQ variant: BF16 weights, F32 activations and output** (task from pm-kernels 2026-12-13; not urgent, after S3 and S4). Consumer: Fuel row 181 (BF16 expert stacks run on the host today). DONE 2026-12-14 for BF16: `GgufMmvqIndexedPlan` (per-row weight ids, out-of-range ids give a NaN row), 4 device tests on sm_89; not timed. Fuel row 181 step 3 also names a CUDA indexed multiply over quantized (Q4_K, Q6_K) stacks, which this row does not cover. | none known | Fuel row 181 |
| H1 | **new emitter crate `baracuda-hip-emit`** (HIP/AMD; follows `baracuda-cuda-emit` naming and keeps the Unpopped version it works with, one-version exception): ranked AFTER S1-S4. First deliverable: state which AMD intrinsics it wants as named operations rather than opaque `ExternCall` (`permlane`, `ds_read_tr`, buffer resources; Mojo 72) and the AMD `MmaAtom` constructors and memory hints it needs (Mojo 71); Unpopped adds typed externs with declared effects and the `MmaAtom` constructors from published ISA tables. Metal Shading Language is Vulkane's. **Stage 1 built and merged (#531; on unpopped 0.152.1 since #553; the first deliverable above is `docs/unpopped-ask-hip-named-ops.md`):** the crate exists with the kernel-layer memory and control subset; NVIDIA-only statements are declined by name; not compiled with `hipcc` (no ROCm on the dev box). No disagreement with the ruling | typed AMD externs with declared effects; AMD `MmaAtom` constructors | asks 1c (Mojo 71, 72) |
| E0 | **Audit `sort` / `argsort` / `msort` for NaN and tie handling** (correctness, ranked AHEAD of E1; found while fixing `TopkPlan`, hotfix baracuda#429). `cmp_swap_needed` in `baracuda_sort.cuh` treats a NaN as "equal to everything" (neither `<` nor `>`) in its non-stable variant (`STABLE == 0`), the same non-strict-weak-order that made `TopkPlan` drop a larger finite value; the stable variant (`STABLE == 1`) also uses a tie-break that depends on the bitonic block direction, which was not analysed. **Audit result (device, RTX 4070 sm_89, f32/f64, both orders, `row_len` 4 to 1000 and 2000 for `argsort`):** `SortPlan` 292 and `ArgsortPlan` 292 violations, all in rows with a NaN (unsorted output, e.g. `[1,NaN,9,2]` ascending gives "NaN then 2"); `MsortPlan` 302, of which 12 are in rows WITHOUT a NaN where it is not stable (its tie-break flips with the bitonic block direction). Fix: the comparator becomes the strict total order of `topk_precedes` (own PR from branch `sort-nan-audit`). Still unchecked there: `argsort_big` (CUB radix, `row_len > 1024`: NaN and signed-zero placement follow the bit pattern). Plan: a device test with NaN rows, ties and the unstable variant for f32/f64 (and f16/bf16 where the plan accepts them), compared with a CPU reference (NaN largest; ties lowest index where an index is returned; for a pure value sort NaN last when ascending and first when descending, stated in the rustdoc), red-first, plus a positive control (the same test goes red on a deliberately broken comparator); if no defect is found, the row records the vectors that were run. Reach and affected versions from `git log -S` plus the published crates, as for #429. Fix, if needed, reuses the strict total order of `topk_precedes`. | a strict total order over (value, index); the TopkPlan convention | pm-kernels follow-up to #429 |
| E0c | **DONE (baracuda#431, alpha.189: keys staged through a NaN-canonicalising kernel before the CUB radix pass).** **`ArgsortPlan` for `row_len > 1024` (CUB radix, `baracuda_sort_big.cuh`) orders a NaN with the sign bit set below `-inf`** (correctness; found by the E0 audit, baracuda#430 scoped it out). The radix sort orders floats by bit pattern: a positive NaN lands last (correct under NaN-largest; the n=2000 audit case passes), a sign-bit NaN (`0xFFC00000` f32 / `0xFFF8...` f64) lands first. Fix: canonicalise NaN keys to a positive quiet NaN before the radix pass (a key-transform kernel into the workspace) or post-fix the segment; `-0.0`/`+0.0` already compare equal. Red-first on the device with the sign-bit NaN rows at `n = 2000` in both orders (the E0 audit test generates them with `signed_nan = true`), reach from `git log -S` plus the published tarball as for #429/#430. | the E0 total order (NaN largest) | pm-kernels sweep, after #430 |
| CI1 | **One self-hosted runner serves a full device-tests run (~5.5 h) per push to main, so runs queue** (CI; measured 2026-11-25 from the Actions API). Runner `TUF-LAPTOP-baracuda-gpu` took the last four started runs: 45407755089 (30 min, schedule), 45517161637 (00:19Z, 5 h 26 m, failure), 45521208562 (05:45Z, 5 h 48 m, success, 40/40 steps; `baracuda-kernels` 1 h 40 m, marlin+awq 1 h 21 m, flashinfer 1 h 20 m, kernels-bench 1 h 19 m), 45564722464 (started 11:33Z, still running). Pushes of 23c42d378 and 05e8cd764 are queued behind it (#430's device result is due about 04:00Z 11-26). **Rule: a queued or in-progress device gate is never read as green**; the freshness detector only checks that SOME run succeeded in the last 7 days. Options to cost and measure before adopting any: (a) a concurrency group with cancel-in-progress for PENDING runs only, so the newest main push is tested and superseded queued ones drop (hidden: an intermediate SHA is never device-tested; a regression introduced and fixed between two runs is invisible); (b) a smoke set per push and the full set nightly (hidden: a break outside the smoke set lands up to a day late); (c) path filters (hidden: a change in a shared header that the filter does not map). | measured run durations | pm-kernels |
| E0d | **DONE (sweep, 2026-11-25).** cummax/cummin NaN sticky (baracuda#432, alpha.190); logsumexp/logcumsumexp infinite inputs and a leading NaN (#434, alpha.193); reduce Max/Min and reduce_max_to/min_to NaN-propagating, first zero kept, infinite identity (#435, alpha.192, BREAKING numerics, Fuel CPU already did); argmax/argmin first NaN (#436, alpha.194, BREAKING numerics, matches Fuel CPU argext-nan). Backward kernels of max/min/logsumexp with NaN/inf probed on the device: IEEE and `x == y` routing, no defect, pinned (`reduce_logsumexp_backward_nonfinite.rs`; max/min NaN rows in `reduce_max_min_backward_ties.rs`). `bincount` takes no weights (integer input, i32 counts), so there is no NaN-weight case. **Left as is:** cumsum first-element -0.0 becomes +0.0 (known deviation from torch, documented, not fixing). Reduce sum/mean/norm2/var/std on NaN/inf probed: IEEE, no defect; probing them found f16/bf16 sum/mean/norm2 accumulating in half, fixed. Selective_scan, ssd scans and histogram already have NaN tests. | NaN-sticky and torch conventions | pm-kernels sweep |
| E0b | **DONE (baracuda#464 wired the composition; test `crates/baracuda-kernels/tests/unique_plan.rs`). History: (baracuda#433, alpha.191: `UniquePlan::run` was a stub returning no output, now declines `Unsupported`; `unique_consecutive` audited: NaN each distinct, -0/+0 one value; the sort+dedup composition was then open).** **Audit `unique` / `unique_consecutive` for NaN and signed-zero semantics** (correctness; after the E0 fix PR). `baracuda_unique.cuh` expects a pre-sorted row (callers run `SortPlan` first, so it inherits the E0 defect until that is fixed) and compares neighbours for equality. Questions to answer red-first on the device: is NaN treated as distinct from NaN (torch.unique: NaN != NaN, so every NaN is its own unique value)? are `-0.0` and `+0.0` one value (they compare equal) and which sign is returned? Convention to state in the rustdoc and `OP-MATRIX.md`; fix only what contradicts it. | torch.unique semantics for NaN and -0 | pm-kernels follow-up to E0 |
| E2 | **DONE (2026-12-10): every plan listed here takes f16/bf16 (half `ArgsortPlan` stops at `row_len` 1024), device test `crates/baracuda-kernels/tests/sort_family_half.rs`.** History: **f16 and bf16 plans for the sort family** (capability gap, found by the NaN sweep 2026-11-26; NOT a null: `SortPlan`, `ArgsortPlan`, `MsortPlan` (+ `MsortBackwardPlan`), `SortBackwardPlan`, `TopkPlan` (+ `TopkBackwardPlan`), `KthvaluePlan` (+ backward), `SearchsortedPlan`, `UniqueConsecutivePlan` and `UniquePlan` (when real, E0b) take f32/f64 (sort also i32/i64) only; measured by reading `src/sort/*.rs` at main 44c79bc9, control: `ssd_chunk_scan.rs` and `flash_sdpa.rs` name f16 and bf16). Spec: the shared `total_order_precedes` with NaN largest, on the half BIT PATTERNS: `-0` and `+0` compare equal and keep index order (as for f32), every NaN payload canonicalised to one largest key before comparing (as E0c does for f32), subnormals preserved (no flush), `+-inf` at the ends; device-tested against the f32 table widened to half (every value exactly representable). Ranking: ASKED Fuel 2026-11-26 whether any model path needs half sort/top-k (top-k sampling logits, MoE routing, argsort of half scores); rank after the answer, LOW until a consumer exists. Consumer: none today (Fuel, 2026-11-26, from its backend census: it binds `TopKLastDim` on CUDA for f32 and f64 only, and host-side top-k / top-p sampling works on f32 slices); a half consumer would be an MoE router (row_len 8..256, k 1..8, batch up to ~8k tokens) or an argsort of half scores, none measured. Fuel re-asks when an MoE router lands; its CPU `TopKLastDim` contract is the same NaN-largest total order. |
| E3 | **CORRECTION (2026-12-08): the per-file grep gave false positives. The pool plans (and, read not run, `InstanceNorm`) already take f16/bf16 through shared validators; the three embedding backward plans were a real gap and take f16/bf16 now. Segment (2026-12-09): the sorted and unsorted forward plans and their backward plans take f16/bf16, device-tested (i32 segment ids). Image (2026-12-09): `GridSample`, `AffineGrid`, `RoiAlign`, `RoiPool` (and their backwards) and `Nms` take f16/bf16, device-tested (driver 621.47); half RoI plans cap the batch at 256 (bf16) / 2048 (f16). No family listed below is still open for half (SORT is row E2).** History: **Safe plans with no f16/bf16 path** (capability table, 2026-11-26, main 44c79bc9; method: every `crates/baracuda-kernels/src/**/*.rs` that defines a `*Plan<` and never names F16/Bf16, 84 of 254 files that define a plan; positive control: the other 170 name both F16 and Bf16). By family: SORT (E2); SEGMENT (`Segment*`, `UnsortedSegment*`: sum/mean/min/max/prod and their backwards, 32 plans; f32/f64/i32); INDEXING (`Gather`, `IndexSelect`, `MaskedFill`, `ScatterAdd` and backwards, `Nonzero`, `OneHot`; f32/f64/i32/i64), EMBEDDING backwards; POOL (`AdaptiveAvg/MaxPool2d/3d`, `AvgPool1d/3d`), IMAGE (`GridSample`, `AffineGrid`, `RoiAlign`, `RoiPool`, `Nms` and backwards), NORM (`InstanceNorm` + backward); and by design float-only or other-dtype: FFT (complex), LINALG (`Eig`, `Eigh`, `Inverse`, `Lu`, `Qr`, `Svd`, `Solve`, batched forms), GEMM `Fp8`/`Int4`/`Int`, `RandomPlan`. Each family is a separate row to rank when Fuel names a consumer. SYS-LEVEL FACTS (read from `crates/baracuda-kernels-sys/kernels/indexing/*.cu` at main 44c79bc9, so the gap is mostly the SAFE PLAN, not the kernel): `index_select_u16` / `index_select_i16`, `gather_u16` / `gather_i16` (and `_i64idx_` forms) are 2-byte bit-copy kernels that are exact for f16 and bf16; `scatter_f16` / `scatter_bf16` (set, not add) and `index_add_{f16,bf16}` (+ `_i64idx_`) exist; `gather_rows_{f16,bf16,f32}` (capture-safe embedding lookup) exists. NOT present at any level: `masked_fill` for a 2-byte element (only f32, f64, i32, bool: needs a `masked_fill_u16` taking the fill value as a bit pattern), `scatter_add` for f16/bf16, `gather_backward` / `index_select_backward` for half. The Rust plans (`IndexSelectPlan`, `GatherPlan`, `MaskedFillPlan`, `ScatterAddPlan`) accept only f32/f64/i32(/i64). So half `IndexSelect` / `Gather` are a plan-routing change onto the existing 2-byte kernels (plus tests), half `MaskedFill` is a new kernel family, half `ScatterAdd` an atomic-add family. RANKING (Fuel, 2026-11-26, from its CUDA binding census at cuda-topk-main@6a479eb79: `Gather` [F32,F64,I32], `IndexSelect` [F32,F64,I32], `MaskedFill` [F32,F64,I32], `ScatterAdd` [F32,F64], `IndexAdd` no CUDA key; all four are Fuel OpKinds with NO half binding on CUDA; Fuel has no OpKind for Embedding*, InstanceNorm, GridSample, Roi*, Nms or Segment*, and did not census pools): 1. `IndexSelectPlan` half: embedding lookup on a half table ([vocab, d] by ids), every LLM path; 2. `MaskedFillPlan` half: Fuel's decomposed FlashAttn masks the [B, Hq, Sq, Sk] scores with `MaskedFill(-inf)` in the attention dtype since fuel#716, and the fused CUDA attention is bound for decode only (GAP-409), so half prefill / window attention reaches an unbound half MaskedFill (Fuel will verify on the RTX 4070 whether it falls back or errors); 3. `GatherPlan` half (take_along_dim, logit gather [B, V]); 4. `ScatterAddPlan` half (embedding backward, half training; `IndexAddPlan` already accepts f16 and bf16 with i32 and i64 indices, read from `src/indexing/index_add.rs`, so Fuel's missing CUDA key for IndexAdd is a binding, not a baracuda gap); 5. pools (conv nets), lowest. NOT MEASURED by Fuel: what Fuel does today for those half ops on CUDA (host fallback vs typed error) and whether its CPU / Metal / Vulkan half kernels exist; "runs in half elsewhere" is unverified. Rows 1-4 are the half-precision ones that would need the NaN table (E0: NaN and -inf through the masked/gathered values) re-run in half, and `MaskedFill` with `-inf` in half is the first to test (a half `-inf` and `-65504` are distinct). Consumer: Fuel, as ranked. **LEDGER of the half INDEXING family (read 2026-11-27T06:44Z, origin/main 849307a6; the INDEXING part of this row is CLOSED for the ranked members):** IndexSelect f16/bf16 SHIPPED (alpha.208, #450); IndexAdd f16/bf16 already half (no work); Scatter (set) f16/bf16 already half (own kernels); MaskedFill + MaskedFillBackward f16/bf16 SHIPPED (alpha.215, #457); Gather, ScatterAdd (CAS add, duplicate order undefined as in torch CUDA), GatherBackward and IndexSelectBackward f16/bf16 SHIPPED (alpha.219, #462). Still open and unranked: embedding backwards, pools (rank 5), segment, image, norm; `Nonzero` / `OneHot` take integer or bool data by design. |
| E4 | **DONE (checked 2026-12-08: slice 1 #460, the fused form E4b #500, #501). The check is opt-in: plain `run` still skips an out-of-range index.** History: **Out-of-range indices raise a typed error, as torch does (device error flag)** (correctness/divergence, found by the half-plan work 2026-11-26; pm-kernels ruling). Today `IndexSelectPlan`, `GatherPlan`, `ScatterPlan`, `ScatterAddPlan`, `IndexAddPlan` (and their backwards) SKIP an out-of-range or negative index: the output cell is left untouched and may hold stale data, with no error (read from the kernels, `baracuda_indexing.cuh`: `if (idx_val < 0 || idx_val >= src_dim_size) continue;`); torch raises. Embedding is a different, intentional policy (an out-of-range or `padding_idx` row is zero). Design: one sticky `int32` flag word per launch (device memory the plan owns or the caller passes), set by the kernel with an atomic store on the first out-of-range index (the same shape as the attention poison flag), read back at the next synchronisation and returned as a typed `Error::IndexOutOfRange`; no host sync is added to the launch path, so a captured graph still replays. Reach: gather / index_select / scatter / scatter_add / index_add / masked ops across every dtype, f32 and half alike. Until it ships, every indexing plan's doc says plainly that out-of-range indices are skipped and torch raises (done in the index-select-half PR). Fuel's answer (2026-11-26, origin/main 5f00c9e25, a grep and a read of the CPU kernels, not exhaustive): Fuel does NOT rely on the skip as a feature; its CPU kernels (`index_add_f32`, `scatter_add_f32`, `index_select_cpu`, `gather_cpu`) already return a typed out-of-bounds error, so this row makes CUDA match CPU; `fuel-nn` one_hot documents a negative sentinel as unsupported; cross-entropy `ignore_index` is its own handled case. NOT established by Fuel: whether a captured decode graph (paged-attention block table / KV pool) can carry a stale out-of-range id at replay; Fuel offers to trace it and run a captured replay with a deliberately stale id on CUDA when the flag lands. Slice 1 SHIPPED (alpha.218, #460): a standalone `IndexBoundsPlan` counts out-of-range values of an index buffer and `check()` raises `Error::IndexOutOfRange`; the existing kernels still skip. Consumer: Fuel (parity with CPU and torch errors). |
| E4b | **DONE (checked 2026-12-08 at d0ea982d; #500, #501): `run_checked` is on the `IndexSelect`, `Gather`, `Scatter`, `ScatterAdd`, `IndexAdd`, `IndexSelectBackward` and `GatherBackward` plans.** History: **Fused form of E4: the indexing kernels set a sticky error word themselves** (correctness/divergence, follow-on to E4 slice 1, pm-kernels 2026-11-26). `IndexBoundsPlan` is a second pass over the index buffer and the caller must remember to run it; the kernels (`gather`, `index_select`, `scatter`, `scatter_add`, `index_add` and backwards, all dtypes) still skip an out-of-range index silently, so the torch divergence stands until they set the word. Design: add a trailing `uint32* err` parameter (null = today's behaviour) to each launcher, set with `atomicAdd` on the first bad index, read at the next sync through the same `check()`; one ABI addition per launcher, a plan-level opt-in. Reach: about 5 families x dtypes x i32/i64 index. Do not close E4 until this ships or is declined. |
| E4c | **DONE (checked 2026-12-11: baracuda#509, test `crates/baracuda-kernels/tests/index_bounds.rs`; device run 48681102028 at aa8405e4, which contains #509, passed). `run_checked` still only counts.** History: **Name the first out-of-bounds index position** (conformance gap, found answering KISS#420, 2026-12-10, read not run). KISS-OPS-6.11-0004 `reject` requires the typed decline to name the first out-of-bounds position in row-major index order; `Error::IndexOutOfRange` carries only a `count` (`IndexBoundsPlan` and `run_checked`). Done when the error also names that position, with a device test. Shipped: `IndexBoundsPlan::run_locating` / `check_located` fill `Error::IndexOutOfRange::first`; `run_checked` still only counts. | nothing | KISS#420, KISS `e1058e1` `spec/ops.md` |
| E1 | **GemmPlan (CUTLASS) epilogues `RowScale` and `TopK`** (perf row, LOW priority, ranked after the sm90 stack S1-S4 and H1; nothing to build now). Consumer: Fuel row 172, Unpopped union rows CUTLASS 35 (`RowScaledMatMul`) and 38 (`TopKLastDim`), items 1-2: both have recipes and CPU kernels on Fuel main and are **already satisfied on CUDA without this row** (`TopKLastDim` binds to `TopkPlan`; the rest composes `GemmPlan` then an elementwise `Mul` / `TopkPlan`). **Today** (`OP-MATRIX.md` lines 61, 62, 391): `GemmPlan` epilogue family is `{Identity, Bias, BiasRelu, BiasGelu, BiasSilu}`; `DenseGemmPlan` is Identity (alpha/beta); `TopkPlan<T>` is bespoke, `{f32, f64}`, `k <= 64`, `row_len <= 1024`, with `TopkBackwardPlan`. **The exact ask:** (1) `RowScale`: a `[M,1]`-shaped scale operand multiplied into each output row (broadcast over N), fused into the `GemmPlan` epilogue; (2) `TopK`: `k` static, outputs values plus `u32` indices, ties break to the lower index, NaN sorts largest (torch.topk), fused or as a second pass over the GEMM output. **Decline set** (what Fuel's CPU path covers and the CUDA path declines today): `TopkPlan` for `f16`/`bf16`, `k > 64`, `row_len > 1024`. **Feasibility (read in the local CUTLASS checkout `C:\Projects\cutlass`, v4.8.1, and its tag `v4.2.0`, the version `baracuda-cutlass-sys` fetches by default; `build.rs`; v2.11.0 under the `cutlass-2-11` feature has no EVT):** `include/cutlass/epilogue/fusion/` exists at `v4.2.0` (13 files) with the sm90 visitor tree: `Sm90ColBroadcast` (a length-M vector broadcast across columns, which is exactly a `[M,1]` row scale) and `Sm90RowBroadcast` in `sm90_visitor_load_tma_warpspecialized.hpp`, so `RowScale` is an EVT multiply by a column-broadcast node **on sm90 (TMA warp-specialised epilogue)**; **first step done (read only):** every SKU in `crates/baracuda-cutlass-kernels-sys/kernels/` is a `*_sm80.cu` (21 files; sm89 runs the sm80 SKUs) and the bias-family ones use the 2.x `GemmUniversalWithBroadcast` + `LinearCombinationBiasElementwise` epilogue, whose broadcast vector runs along N, so it cannot express a per-row `[M]` scale. The sm80/sm89 route to `RowScale` is the 2.x EVT, which exists at `v4.2.0`: `epilogue/threadblock/fusion/visitor_2x.hpp` with `VisitorColBroadcast` (`visitor_load.hpp`), driven through `gemm/kernel/default_gemm_universal_with_visitor.h`; no in-tree C++ example uses `VisitorColBroadcast` (the CUTLASS Python EVT emitter is the usable reference), so it is feasible but unproven here (nothing compiled). `TopK`: `sm90_visitor_topk_softmax.hpp` (present at `v4.2.0`) is a Top-K plus Softmax reduction across N that zeroes the rest, **K is 2 or 4 only and it outputs softmax-weighted values, not values plus `u32` indices**, so it does not meet the ask; general `k` with indices needs the whole row of `N` outputs, which spans tiles when `N` exceeds the tile width, so it is a second pass or a split reduction, not an EVT node. Nothing was compiled or run. **Lane-day estimate (a guess, not measured):** `RowScale` 2-3 days (EVT broadcast node, SKU matrix, tests against the CPU recipe); `TopK` 5-8 days and lower value (the composed path costs one extra pass over a `[M,N]` result). | typed epilogue ids in `GemmPlan`; CUTLASS 4.2.0 EVT headers | Fuel row 172 items 1-2 (pm-kernels relay of Fuel's ask) |

Source: Unpopped `docs/ir-union-asks.md` (`origin/lane/union-rulings-1125`). Rank: after the in-flight `pin-advisory` fix (SUP-004), ahead of non-union work.

## Pre-1.0 must-haves

Work that needs to land before the `0.1.0-beta.0` cut. Ordered by
priority within the section.

### CodeRipper hygiene leftovers (from the 2026-10-14 portfolio triage; not done in #178)

- **`version-consistency`** (4 High): `baracuda-cuda-emit` and `baracuda-cuda-parse` (0.17.1 at alpha.107) follow the `unpopped`
  line by the documented versioning exception; `baracuda-examples` and `xtask` are `0.0.0` non-publishable members.
  DONE at alpha.110 — waived via 4 `[[allow]]` entries in the repo-local `.coderipper.toml` (not a version change).
- **SUP-001** (Medium): DONE at alpha.109 — `--locked` on 20 `ci.yml` sites; one site (`tools/kiss-ref-diff`, its own
  resolution root, no committed lock) is a PM-ruled waiver, commented in the workflow.

### Cross-implementation benchmark suite vs PyTorch / cuDNN / cuBLAS

The Phase 29 bench harness in `crates/baracuda-kernels-bench/` already
covers **~58 ops / 319 rows** with cuBLAS / cuDNN reference comparisons
AND a frozen-on-disk PyTorch timing baseline (measured 2026-09-01 —
this text previously said "~10 ops, no PyTorch", which was stale). For
1.0 we want a perf-vs-baseline table per release across the full op
matrix, with both NVIDIA-library references and the PyTorch comparison.

**The PyTorch comparison path is DECIDED and implemented, not open:**
candidate 2 (frozen reference values on disk) — `refresh_pytorch_baseline.py`
generates per-cell timings under PyTorch's CUDA path once, dumps them to
`bench-baselines/pytorch_*.json`, and the harness reads that in-process
(no build/test PyTorch dep). Candidate 1 (`tch-rs`, a LibTorch build +
distribution dep) and candidate 3 (out-of-process Python, rejected in
Phase 29 as too slow) were declined. The baseline is **timing-only**;
numerical correctness lives in `kiss-ref-diff` + on-device parity tests,
not here. Full plan + the remaining work:
`docs/planning/foundational/13-benchmark-suite-pytorch-completion.md`.

**Scope (remaining):**

- Extend the criterion + CUDA-event harness to the full op matrix
  (`OP-MATRIX.md`, 21 categories), ordered by value (Loss, Linalg,
  Quantization, Sort, Segment, Image, FFT, Indexing, then backward
  passes). Needs a PyTorch env on the target GPU box to regenerate
  refs. **Loss done** (2026-09-05: 4 ops × f32/f16/bf16). **Linalg rolled up at alpha.141 (cholesky values superseded at alpha.143, see the cholesky row)**
  (`benches/linalg.rs`, wave 2): the bench times `cholesky` and `lu` at f32,
  N256 / N512 only (4 cells; the source's f64 / other-op axes are not benched),
  one `--quick` observation each, vs the frozen PyTorch baseline. NOT a quiet run
  (Balanced power plan, other lanes' cargo processes, laptop GPU at 1605/3105 MHz);
  a quiet run (`docs/guides/kernel-bench-reports.md`) is still open. Re-derive the covered/total counts before citing them
  — `grep -c '^### `' crates/baracuda-kernels-bench/BENCHMARKS.md` for
  the numerator; this line no longer carries them because the ones it
  used to carry ("~58 ops", "167 Plan rows") went stale silently.
- Harden the frozen-ref contract: per-baseline provenance (device +
  git SHA) and a stated regeneration trigger with scheduled drift
  detection (`pytorch-baseline-liveness.yml`). **Done** — see the plan.
- Add a per-cell liveness assertion (finite / shape / dtype) — a
  liveness check, not a numerical reference. **Done** — `assert_cell_live`
  in `baracuda-kernels-bench`, live in 11 benches (#56, rolled out #58).
- Auto-generate the `BENCHMARKS.md` rollup from the per-bench CSVs via
  `tools/build_benchmarks_table.py`. **Done** — the script is tracked and
  generates the whole marked section; it also refuses a regen that would
  drop op families (#79), a guard whose own limit is recorded in its
  comment (#84).

**Why pre-1.0:** 1.0 needs a credible perf story. "Faster than X /
within Y of Z" claims belong in the release announcement, and the
bench infrastructure is what backs them.

### API freeze + 1.0 stability review

**Slice 1 done (alpha.97, docs-only):** census, mechanical classification and the *proposed*
breaking-change policy are in [`docs/planning/api-freeze/`](docs/planning/api-freeze/README.md);
the `Element` split is resolved as "keep and document" (Unpopped-owned). **C-ABI policy ruled 2026-10-14 (board 198):** from 1.0 it
does not break within a major (`docs/planning/api-freeze/README.md` §4.2). **Open:** per-family review of the ~9.9k `stable` items. `0.1.0-beta.0` not cut. (The descriptor `#[non_exhaustive]` pass, the `unpopped_vocab::*` glob re-export and the 8 deprecated items are done, R3 / R5.)

**Next unblocked slices (mechanical, from `docs/planning/api-freeze/items.tsv`; no decision needed):**
(a) and (b) **done (alpha.99)**: `kernels-families.tsv` and `r2-worklist.tsv` (257 `*Descriptor` structs
are the R2 target; 307 `*Args` stay literal). (c) **recorded as process (alpha.100)**: re-run the census at each release gate
(`docs/planning/api-freeze/README.md` §7.2); (d) **measured**: Fuel `e6cbf782` uses 0 of 257 `*Descriptor`s, so R2
has no Fuel exposure (lightbulb / crates.io dependents unmeasured). Open: (e) per-family owner review (R6),
R2 itself (a breaking pass; needs the C-ABI/policy adoption on board 198 first). **R1 done (alpha.98).**

**Scope:**

- Review every `pub` surface across the workspace; categorize each
  item as stable / `#[doc(hidden)]` / candidate-for-removal.
- Document the breaking-change policy (semver discipline for 1.x,
  what counts as a breaking change at the FFI layer, etc.).
- Resolve the `T: Element` vs `T: DeviceRepr + Copy` trait-bound
  split. Today split by whether sub-byte dtypes need to participate
  (see Phase 13 pragma). Either unify under a new umbrella trait or
  document the split as intentional.
- Cut `0.1.0-beta.0` once the surface settles, then `0.1.0` after a
  stabilization window.

**Why pre-1.0:** the version cut.

### Conv / pool strided siblings via cuDNN (NHWC fast path)

`cudnnSetTensorNdDescriptor` natively takes per-axis strides, and
**channels-last (NHWC) is often *faster* than NCHW on tensor cores** —
so this isn't a rare-fallback convenience, it's a real perf layout
the bespoke families already support. Plumbing strides from
`TensorRef` into the cuDNN descriptor rather than a new kernel.

**Scope:** strided sibling for each Conv / Pool family that today
forces `Contiguize` at the plan layer. Most of the work is in the
descriptor-builder layer; the kernels themselves don't change.

**Not candidates for a strided sibling** (recorded so a future sweep
doesn't over-reach): **GEMM** is already covered — cuBLAS / CUTLASS
expose transpose flags + leading dimension + strided-batched, which
handle the realistic non-contiguous matmul cases; truly-arbitrary
inner-stride GEMM needs a copy anyway (tensor cores want aligned
vector loads). **Linalg (cuSOLVER)** is column-major `lda`-only — a
strided sibling would copy internally, so no gain over an explicit
`Contiguize`. **Sort / TopK / segment / image** are bespoke but
low-value on a non-contiguous path. Decision rule: a strided sibling
earns its keep only when `cost(strided) < cost(copy) + cost(contig)`
AND the backend expresses the strides at full speed.

**Bar: demonstrated need** — add per a real caller or a measured copy
cost, not for completeness; the sibling surface is already large (FFI
symbols + tests + `can_implement` companions per family).

**Why pre-1.0:** the bench suite will measure this and the gap will
be obvious in any NHWC-preferring downstream (vision models, Triton
backends, etc.). Better to land before publishing comparison tables.

### cuFFT advanced data layout (strided sibling)

cuFFT's "advanced data layout" (`istride` / `idist` / `ostride` /
`odist`) is native; lets callers FFT a non-contiguous slice without
packing. **Already exposed** as `baracuda_cufft::PlanMany::new` (embed
arrays + strides + dists); verified on device at alpha.133 by
`strided_c2c_columns_match_contiguous` (column FFT of a row-major matrix
vs contiguous `Plan1d`). Note cuFFT ignores stride/dist when the embed is
NULL. Not covered: a strided sibling for the 2-D/3-D plan types.

**Scope:** strided sibling for the FFT families. Same descriptor-
plumbing pattern as the cuDNN work above.

**Why pre-1.0:** small marginal cost once the cuDNN pattern is
established, and rounds out the "no `Contiguize` copies on library-
backed paths" 1.0 story.

### `baracuda-cuda-seam` publishability � UNBLOCKED (alpha.151, 2026-10-23)

Fuel published `fuel-kernel-seam{,-types}` 0.22.4 (has `JitRequest::target` and
`OpAttrs::region_key()`), so the crate now depends on registry versions only; the git pins
are gone. **DONE at alpha.161:** `publish = false` dropped and `fuel-kernel-seam{,-types}` moved to
0.23.0; the publish set is `baracuda-cuda-seam` alone. Fuel's consumer side (`fuel-dispatch/Cargo.toml:70`, cuda-emit
`features=["seam","nvrtc"]`) must move to `baracuda-cuda-seam` � the `seam` feature is gone
since cuda-emit 0.16.1.

### Dependency pass #130 � last row: `libloading` 0.8 -> 0.9 (WAITING on an admin, since 2026-10-23)

On `main` (read 2026-10-23) `bindgen 0.73`, `syn 3`, `criterion 0.8`, `sha2 0.11` and the kiss-ref family `0.4.0` are current. Only `libloading` (0.8, latest 0.9.0) is stale. Its blocker is the one CireSnave lifted on 2026-10-08 (*"Feel free to raise the minimum Rust version on any project."*): 0.9 needs Rust 1.88, so `baracuda-core`'s declared floor goes 1.85 -> 1.88. One change, per the 2026-09-17 PM order: bump `libloading`, raise the floor, rename the CI job `MSRV 1.85 (driver-free surface)` -> `MSRV (driver-free surface)`, and drop the 22 unused `libloading` declarations in the `-sys` crates. **The rename waits for an admin to change the required status context first** (it is one of 7 on `main`; renaming first would leave `main` waiting on a check that never reports; owner decision item 31). Code: `loader.rs:49` needs `*candidate`; changelog note for the reshaped `LoaderError::Libloading`.

### CodeRipper portfolio baseline (advisory; first sweep 2026-10-23, PR #227 head e0cb2329, CodeRipper `789b0122`)

Source: the `portfolio` job's log (run 40013917052, job 120620977814). Advisory, not a required check; one row per failing rule, none silenced.

- **`version-consistency` (4 High): already waived**, no work. `baracuda-cuda-emit` / `baracuda-cuda-parse` follow Unpopped (CHANGELOG 'Versioning exception'); `baracuda-examples` and `xtask` are `publish = false` at 0.0.0. Waivers live in `.coderipper.toml`.
- **`SUP-004` (4 Medium): a path outside the crate.** `crates/baracuda-nvjitlink/tests/gpu_smoke.rs:11`, `crates/baracuda/examples/graph_capture.rs:16`, `crates/baracuda/examples/hello_kernel.rs:12` read `../../baracuda-driver/tests/kernels/vector_add.ptx`; `crates/baracuda/examples/hello_runtime.rs:17` reads `../../baracuda-runtime/tests/kernels/vector_add.ptx`. A packaged crate does not contain the sibling crate's file. **DONE at alpha.157:** each crate now carries its own copy (`crates/baracuda-nvjitlink/tests/kernels/vector_add.ptx`, `crates/baracuda/examples/kernels/vector_add{,_runtime}.ptx`, byte-identical to the originals). Re-run the sweep to confirm.
- **`lint-suppression` (3 Low): `allow(unused_variables)` with no reason.** `crates/baracuda-cutlass/src/plan.rs:3407`, `crates/baracuda-kernels/src/attention/flash_sdpa.rs:1334`, `crates/baracuda-kernels/src/attention/flash_sdpa_backward.rs:904` (each a `cfg_attr(not(feature = ..), allow(unused_variables))`). **DONE at alpha.157:** each has a `reason = "..."`. Re-run the sweep to confirm.
- **`licence` (3 Medium), needs a CireSnave/PM ruling before any edit:** `LICENSE-MIT` names a person as the copyright holder; 1253 of 1254 source files carry no `SPDX-License-Identifier` in their first 15 lines (first hit `crates/baracuda-bench-stats/src/lib.rs:1`); 1 file names a person in a copyright line (`crates/baracuda-kernels/src/attention/flash_decoding.rs:1`, `SPDX-FileCopyrightText`). Whether those are findings to fix or the intended holder is a decision, not a lane edit; provenance and credit stay (portfolio rule, EXPECTATIONS 6.4a).
- **Tool limit, not a finding:** `reachability`, `unused-return-values` and `unused-parameters` did not run: this repo's root is a virtual workspace, and CodeRipper wants `--project <member directory>` (job exit 3, 'check error'). The reusable workflow passes `--project .`; it needs a CodeRipper-side fix or a per-member input. Until then those three rules assert nothing for baracuda.

### Clippy on the nvcc crates: lib, `-sys --all-features` and `--tests` gated; `baracuda-kernels --all-features --tests` open

CI's `--all-features` clippy step covers only the CUDA-free crates, so the nvcc crates were never linted. Measured with `DOCS_RS=1 cargo clippy --locked -p <crate> -- -D warnings`. **Done:** the `baracuda-kernels` lib (default features), `baracuda-kernels-sys` (also `--all-features --tests`: 56 `missing_safety_doc` from six `conv_cudnn_facade.rs` macros whose docs said `# Safety:` instead of a heading, 1 `unnecessary_cast`), both cutlass `-sys` crates, and `baracuda-kernels --tests` (`--keep-going` reached every test target: 11 doc-list-indentation errors in 5 files, no collapsible `if`s) are clean and gated by the `clippy nvcc` CI steps. **Done at alpha.6:** the `baracuda-kernels` `--all-features` lib (142 errors: 84 `missing_debug_implementations`, 54 `unnecessary_cast` of `stream.as_raw()`, 4 non-snake-case `dA_ptr`..`dD_ptr`, 1 doc-list indentation) is clean and gated by the `clippy baracuda-kernels (DOCS_RS, all features)` CI step. **Done at alpha.10:** `baracuda-kernels --all-features --tests` is clean (789 errors at alpha.6 -> 0) and gated by the `clippy baracuda-kernels (DOCS_RS, all features, tests)` CI step. File-level `#![allow]`s with reasons remain for `needless_range_loop`, `manual_clamp`, `neg_cmp_op_on_partial_ord`, `identity_op`, `erasing_op` and arbitrary-value `approx_constant` (see CHANGELOG alpha.9 / alpha.10). The 142 was lib-only because cargo does not reach test targets while the lib fails; with the lib clean, ~180 integration-test targets report >1000 errors (`--keep-going`, alpha.6 tree): 278 same-type pointer casts, 84 `unnecessary_parentheses` around closure bodies, 46 `let_and_return`, 36 `excessive_precision`, 25 `unreadable_literal`-style hex grouping, 21 `useless_vec`, ~90 `needless_range_loop`, plus a long tail. Needs its own plan (mostly mechanical; `clippy --fix` per test file).

### CodeRipper second sweep (members covered; a70b4c05, a48fc6cc; 2026-10-23)

Source: the `portfolio` job on `main` (run 40025510102, job 120660567241). `SUP-004` and `lint-suppression` no longer appear (fixed at alpha.157). One row per rule:

- **`reachability` (753 Medium/Medium findings, 40 crates):** nearly all say "`X` has zero callers found within this crate" for a `pub` item of a library crate, which is the public API by design (largest: `baracuda-cuda-sys` 212, `baracuda-runtime` 63, `baracuda-cudnn` 61, `baracuda-cvcuda-sys` 33, `baracuda-cusparse` 32, `baracuda-cupti` 32). The rule cannot see downstream callers (Fuel, lightbulb, crates.io dependents), so this is the PM's "kept as API" class: needs a ruling (waive pub API of published libraries, or scope the rule to non-`pub` items), not 753 deletions. Worth reading separately, because they are real candidates for dead code: the 9 `baracuda-cuda-seam` hits (`BaracudaSynthesizer`, `synthesize`, ... are the crate's whole purpose, consumed by Fuel, so that is the same class) and the 5 `baracuda-cuda-emit` helpers (`emit_cast_helper`, `emit_coord_unravel_helper`, `emit_dtype_promote_helper` ...). **Decided at alpha.163: keep.** The three `pub` ones are crate-root API, tested, and consumed as emitted source by Unpopped's `ondevice` validation; the other two are private and reached only through them. Declared in their docs; the rule's public-API declaration is with the CodeRipper lane.
- **`unused-return-values`, `unused-parameters`:** 0 findings where they ran.
- **Did not run (21 check errors), so these assert NOTHING for those crates:** `baracuda-kernels`, `baracuda-kernels-sys`, `baracuda-kernels-bench`, `baracuda-ozimmu`, `baracuda-flashinfer`, `baracuda-flashinfer-sys` (the CodeRipper build of an nvcc crate has no CUDA toolkit on the hosted runner, so the crate's build fails and the rules refuse to report), and `baracuda-examples` (`No such file or directory`). The nvcc crates are most of the code. Fixing needs either a self-hosted runner with CUDA (CireSnave board 241) or `DOCS_RS=1` in the sweep environment, which is a CodeRipper-side input.
- **`licence` (3 Medium):** unchanged, board 263.

### Queued for the 2026-11-18 daily PR (PM [NOTICE] 2026-11-17, CodeRipper run at `a043b93`)

- **SPDX headers (SUP-016): done 2026-11-18 except 67 files.** `tools/add-spdx-headers.py` (mirrors SUP-016's file set; `--apply` prints every file touched and before/after) stamped 1222 files: 1289 of 1292 missing before, 67 after. 58 of the 67 are in 8 crates whose root has a NOTICE/ATTRIBUTION/third-party record (`baracuda-cutlass`, `-cutlass-kernels-sys`, `-cutlass-sys`, `-forge`, `-kernels-sys`, `-ozimmu-sys`, `-tensorrt`, `-transformer-engine-sys`): they may be derived from other people's work, so they wait for a per-file provenance decision (PM/CireSnave) rather than getting our identifier; the other 9 say "derived from"/"ported from" in their first 60 lines (prose, one real provenance statement: `baracuda-ozimmu/tests/n_blocking_smoke.rs`) and were un-stamped on the PM's control.
- **WSP-010 (High): resolved 2026-11-18.** `baracuda-cuda-seam` (0.47.1) follows Unpopped's MAJOR.MINOR by CireSnave's documented exception, and its `.coderipper.toml` waiver still used the pre-0.47.5 rule id `version-consistency`; it now says `WSP-010` like the other four. CodeRipper 0.47.10 reports 5 waived, 0 findings both with and without the edit (the old id was still honoured there), so the edit removes a dependence on an alias rather than changing today's result. The pin was not changed.
- **Dependency-security CI job (pm-kernels [TASK] 2026-11-17):** none today (0 `deny.toml`, 0 cargo-deny/audit hits under `.github` at `aaf5c3347`). `cargo audit` on `Cargo.lock` at that ref: 0 vulnerabilities, 0 warnings (control: a lockfile with `time 0.1.43` reports RUSTSEC-2020-0071). Required job (pm-kernels ruling, same day): `cargo-deny` with advisories, licences, bans and sources, using fishstringer's `deny.toml` as the template (we publish crates and bundle NVIDIA-adjacent files, so the licence check matters); `cargo-audit` may also run but covers advisories only. Run it on a schedule and on PRs touching `Cargo.lock`; fix any vulnerability by upgrading, ignore only when no fix exists, with a reason and a 30-day expiry.
- Not ours: MOD-011 `-sys` Medium flood (2855 findings) is fixed in coderipper#362.

## Pre-1.0 nice-to-haves

These would tighten the 1.0 surface but aren't blockers.

### Linalg `cholesky` vs PyTorch: re-measured at parity (N256) to ~1.4-2x slower (N512), cause unknown

**Correction of the alpha.141/#213/#214 text:** the first Linalg rollup row (cholesky f32 N256 1.65 ms,
N512 3.46 ms = 0.26x / 0.17x of PyTorch) was ONE noisy `--quick` observation and is not reproducible: on the same
box, same plan, same cells, a second run under the `gpu-run` lock (alpha.142 tree, `benches/potrf_direct.rs`,
21 samples per cell) gives **N256 540 us (min 465), N512 1.13 ms (min 986)** for `CholeskyPlan::run` with
CUDA-event timing as in `BENCHMARKS.md` - about 3x faster than the rollup row, with no code change in between.
Against the frozen PyTorch baseline (422 us / 578 us; 2.14.0+cu126) that is **0.78x / 0.51x**, not 0.26x / 0.17x.
The claim "4-6x slower" was wrong; what remains (parity at N256, ~1.4-2x at N512) is real but small enough that
this box's run-to-run spread (next row) must be settled before it is quoted again.

What the same run shows (f32, lower, medians, `potrf_direct.rs`):

| | N256 | N512 |
|---|---|---|
| `cusolverDnSpotrf` direct, per-call events | 509 us | 1048 us |
| `CholeskyPlan::run`, per-call events (= BENCHMARKS.md method) | 540 us | 1128 us |
| direct, 50 back-to-back launches, wall-clock / 50 (= PyTorch column method) | 509 us | 1030 us |
| plan, same pipelined method | 491 us | 1058 us |
| direct, host time to ENQUEUE 50 launches / 50 | 506 us | 1019 us |
| direct, GPU event span over 50 launches / 50 | 501 us | 1010 us |

* **Plan overhead is not the gap:** plan vs direct differ by <= 7% (inside the p90 spread of ~10%), per-call and
  pipelined.
* **Measurement discipline is not the gap:** per-call-events and pipelined wall-clock agree within ~5%.
* **The op is host-launch-bound:** host enqueue time ~= device time ~= total, so nothing overlaps; a loaded CPU
  (other lanes' `cargo` processes were running in both runs) is a candidate for the 3x run-to-run difference
  between this run and the rollup run, but that is untested.
* **What remains unexplained:** cuSOLVER `potrf` itself takes ~1.0 ms at N512 here while PyTorch's frozen number
  is 578 us, so PyTorch's `cholesky` is probably not calling plain `cusolverDnSpotrf` (or not the same
  algorithm) at this size; **not verified, torch is not installed on this box** (`import torch` fails), so it was
  not re-run in the same session.

**Re-run of the actual `benches/linalg.rs` (13:45 PDT, 4 runs, one `gpu-run` hold, sm89 only):** the harness
that produced the 1.65 ms does NOT reproduce it. Per-run medians (us), `PyTorch / baracuda` in brackets
(PyTorch = frozen 422 / 404 / 578 / 1243 us):

| cell | run 1 | run 2 | run 3 | run 4 |
|---|---|---|---|---|
| cholesky N256 | 372 [1.14x] | 422 [1.00x] | 516 [0.82x] | 442 [0.96x] |
| cholesky N512 | 1047 [0.55x] | 956 [0.60x] | 1153 [0.50x] | 784 [0.74x] |
| lu N256 | 460 [0.88x] | 476 [0.85x] | 496 [0.81x] | 384 [1.05x] |
| lu N512 | 1009 [1.23x] | 1010 [1.23x] | 1024 [1.21x] | 1015 [1.22x] |

So: cholesky N256 is at parity (0.82-1.14x), cholesky N512 is ~1.4-2x slower (0.50-0.74x), `lu` N512 is ~1.2x
FASTER than PyTorch and very tight (1009-1024 us). The rollup run's `lu` cells (574 / 1227 us) were also slower
than all four of these (1.2-1.5x on N256, 1.2x on N512), and its cholesky cells 3.5-3.8x slower than the median
of these (1650 vs 432 us at N256, 3458 vs ~1000 us at N512): the rollup run was a uniformly slow session, and cholesky (many small host-launched kernels) was hit far
harder than `lu`.

Box state of the micro-bench run (11:46 PDT): RTX 4070 Laptop, driver 617.42, P0, SM 1605 of 3105 MHz, 0%
utilisation, no other GPU compute process, Windows power plan Balanced, three other `cargo` processes plus
`cargo-clippy` running (started 11:44:29-11:44:50). NOT a quiet run.

**Next step:** a quiet-box (High performance plan, idle CPU) pair of runs of `potrf_direct` plus a same-session
PyTorch `torch.linalg.cholesky` timing (needs torch on the box) to settle the remaining 1.2-2x and the
run-to-run spread. Priority: nice-to-have; no caller has asked.

### Bench run-to-run spread on this box (measured; cause of the 3x not found)

The same code gave `CholeskyPlan` cells that differ by ~3x between two sessions (rollup run 1.65 ms vs 0.37-0.52 ms
for the same N256 cell hours later). What was measured to explain it (all on the 4070 Laptop, `gpu-run` lock held,
Balanced power plan, SM clock 1605 of 3105 MHz in every snapshot, 0% GPU utilisation, other lanes' `cargo` processes
on the box throughout):

* **Within a session the spread is ~1.3-1.4x:** 12 runs of `potrf_direct` (3 at ambient, 3 with 16 busy-spinner
  processes added, 3 with 32, 3 at ambient again; plan N256 medians 385-551 us, N512 820-1138 us; per level N256: ambient 385-510, +16 spinners 402-442, +32 407-551, ambient again 386-436) and 4 runs of
  `benches/linalg.rs` (N256 372-516 us, N512 784-1153 us). Across the two `linalg.rs`-vs-`potrf_direct` binaries
  the numbers agree, so it is not the harness.
* **Added CPU load did not explain it:** 16 and 32 spinner processes did not raise system CPU above the ambient
  41-73% (other lanes already keep it there) and did not move the medians systematically. The one natural data
  point with a single post-run CPU sample of 99% (`linalg.rs` run 3; the other three samples were 41-77%) was the
  slowest cholesky N256 run (516 us vs 372-442), ~1.2-1.4x, not 3x; one sample per run, so only suggestive.
* **GPU clocks / thermals did not differ:** 1605 MHz and 64-73 C in the rollup run and in every later snapshot.
* **Not tested, so not excluded:** a heavier CPU load than 99% system-wide with normal-priority spinners (an idle
  box was not obtainable: other lanes were always building); the nvcc cache / build state of the rollup run (a
  whole-suite build immediately before the benches, which ran sequentially in one hold: a warm-up or heat-soak
  effect); the rollup's `--features sm89,cudnn` vs `sm89` build; time of day.

**Limits:** no cause for the 3x was found; an idle-box vs loaded-box comparison was NOT done (idle was not
obtainable and the spinners did not create a heavier-than-ambient load). Treat any single-observation ratio from the
suite as +-2x until the quiet-box refresh below exists. **Next step:** the quiet-box refresh (below), run twice in
one session and once on another day, so within- and across-session spread are both on record.

### Whole-suite benchmark refresh on a QUIET box (open; blocked on a quiet box)

`BENCHMARKS.md`'s generated rollup is from one noisy run (alpha.141: Balanced plan, other lanes' builds running); its
`cholesky` / `lu` rows are known to be superseded (correction note above the block). **Precondition:** a quiet
box in the sense of `docs/guides/kernel-bench-reports.md`: High performance power plan (only if CireSnave agrees to
the setting; otherwise the table must state the plan), no other lane building or running GPU work (hold the
`gpu-run` lock for the whole run, nvcc build first and outside the bench phase), nothing else using the CPU, GPU
idle ~1 min before. **Procedure:** the documented one (`tools/build_benchmarks_table.py` docstring: clear
`target/criterion/phase29/*.csv`, 20 CSV-emitting benches with `--features sm89,cudnn`, count the CSVs first), run
TWICE back to back and keep both CSV sets, so each cell can carry a within-session repeat; record the box state
(`nvidia-smi` clocks/temperature, power plan, process list) before / mid / after in the PR.

### `baracuda-forge` `builder.rs` split (candidate, not scheduled)

`crates/baracuda-forge/src/builder.rs` has 778 non-comment lines (Codacy file-size metric; waived by the PM
2026-10-14 as pre-existing). It is also the file that differs most from its cudaforge origin (378 lines;
`crates/baracuda-forge/NOTICE`), so a split along the builder's concerns (source selection, nvcc flag
assembly, cache/hash, link step) would be the place to also make the cudaforge-derived parts explicit.
Not provenance-driven; no consumer asked.

### FlashInfer direct-FFI smoke tests

Phase 46/66 ship 8 safe-wrapper test files
(`crates/baracuda-flashinfer/tests/`) but zero direct-FFI tests.
The safe-wrapper tests exercise the FFI symbols indirectly; direct-
FFI tests would only catch marshalling bugs (wrong pointer types,
wrong cardinality). **Marginal value** — listed for completeness.

### f64 in-place dispatch for SMEM-staged normalizers

Phase 65b/c shipped SMEM-staged
RMSNorm / LayerNorm / Softmax / LogSoftmax with the in-place
contract for f32 / f16 / bf16 only; f64 falls back to the legacy
multi-pass-global kernel which is **not** in-place safe.

**Scope:** add `block_reduce_sum_f64` (and `_max_f64` / `_min_f64`)
to `crates/baracuda-kernels-sys/kernels/include/baracuda_smem_reduce.cuh`,
then specialize each SMEM-staged kernel for `double`. ~1 day if Fuel
ever needs f64 in-place for these ops.

**Why deferred:** Fuel hasn't asked. BN / GN / IN already cover f64
in-place by construction (Phase 65d) so the f64 SMEM gap is only on
the row-shape normalizers.

### Automatic layout planner (layout-for-next-op)

baracuda today is layout *mechanism* (strided kernels + caller-
specified `PermutePlan` / `ContiguizePlan`), with *policy* pushed
downstream to the Fuel autotuner. A planner that inspects the next
op's preferred layout and emits either a zero-copy logical reorder
(rewrite the `TensorRef` `shape` / `stride` arrays — no kernel) or a
physical `PermutePlan` copy when the downstream kernel can't consume
that stride pattern would close the "ideal layout for the next
kernel" gap. Prereq: each `Plan` would need to expose a layout-
requirement / preferred-layout hint (innermost axis, stride-1
constraints, NHWC preference) plus a rough strided-vs-(copy+contig)
cost — the same machinery as the sibling-racing judge. Natural home is
the autotuner layer (downstream Fuel,
or a new `baracuda-plan` crate sitting on top of the kernels crate).
Pairs with the cuDNN strided siblings item above.

**Why nice-to-have:** unblocks downstream perf work but isn't
load-bearing for 1.0 if downstream is willing to make layout
decisions itself.

### Flash SDPA perf gap at Hq=Hkv=32, Q=K=2048, D=128, f16 — ✓ FIXED

**Fix** (commit `833f862`, 2026-06-04): `fa2` enabled as a default
cargo feature. The `should_use_fa2` heuristic auto-routes the
standard MHA shape to FA2 → **1.66ms (50% faster than PyTorch)**.
The original analysis below is preserved for the record.

---

Phase 73.3 bench surfaced a **~100× perf gap** vs PyTorch at the
plain-MHA shape: baracuda reports ~270ms per launch, PyTorch reports
~2.5ms.

**Root cause** (Phase 73 follow-up profiling, 2026-06-04): the bench
is NOT an artifact — the bespoke kernel really is ~100× slower than
PyTorch at this shape. The `FlashSdpaPlan::select` always picks
`ArchSku::Sm80` (the Phase 10 trailblazer kernel,
`flash_sdpa_fw_kernel<T>` in `baracuda_flash_sdpa.cuh`). That kernel
performs the QKᵀ and SV matmuls as **scalar fp32 FMAs**:

```cuda
// kBr × kBc = 4096 output cells of S, 128 threads/block → 32 cells/thread.
// Each thread serially walks d_k = 128 and accumulates in fp32 with no
// tensor-core MMA, no warp cooperation, no cp.async.
CT acc = (CT)0;
#pragma unroll 4
for (int d = 0; d < d_k; ++d) {
    CT qv = load_ct<T>(sQ[r * d_k + d]);
    CT kv = load_ct<T>(sK[c * d_k + d]);
    acc += qv * kv;
}
```

For Hq=Hkv=32, Q=K=2048, D=128 f16 that's:

- 1024 blocks × 128 threads × 32 K-tiles × 4096 S cells × 128 dot-loops
  = ~16 G scalar fp32 FMAs.
- RTX 4070 scalar fp32 throughput is ~24 TFLOPS — even at peak that's
  ~700µs of arithmetic, plus SMEM-thrash and bank-conflict overhead
  pushes wall-clock to ~270ms (380× over peak).

PyTorch's 2.5ms uses cuBLAS / cuDNN MMA tensor-core kernels: the same
16 G FMA work runs at ~6.4 GFLOPS/clock on tensor cores instead of
~78 MFLOPS/clock on scalar units → ~80× speedup math-only, plus
better memory ordering.

**Why isn't this routed to a faster kernel?**

1. **`FlashSdpaSm89Plan` (Phase 10/17)** — sibling for sm_89 with
   cp.async, but still scalar FMAs. ~10× faster than the sm_80
   trailblazer but still ~10× slower than PyTorch. NOT auto-routed;
   callers must construct the sibling plan directly.
2. **`BackendKind::FlashAttentionV2`** (Phase 42 vendored Tri Dao FA2)
   — uses tensor cores and matches PyTorch's reference kernel.
   Gated behind `fa2` cargo feature. The `should_use_fa2` heuristic
   in `flash_sdpa.rs` would auto-route this shape (seq_q × seq_k =
   4M ≥ 1M threshold) when the feature is enabled, but the bench
   was built without `--features fa2`.

**Fix options** (none yet implemented):

| Option | Effort | Result | Trade-off |
| --- | --- | --- | --- |
| (a) Auto-enable `fa2` by default | trivial | matches PyTorch (2.5ms) | adds vendored FA2 to every build; mid-context shapes can stay on bespoke |
| (b) Rewrite bespoke with tensor-core MMA | 1-2 weeks | ~PyTorch (2.5ms) | own the kernel; no fa2 dep |
| (c) Auto-route to FA2 when fa2 feature is on | trivial | matches PyTorch when fa2 is on | opt-in; default builds still slow |

Bench currently uses default build (no `fa2`) so it hits the sm_80
trailblazer. The 270ms / 2.5ms = ~108× gap is real, but ONLY for
default-feature builds.

**Empirically validated with `cargo bench -p baracuda-kernels-bench
--bench sdpa_gqa --features fa2 -- --quick`** (RTX 4070, 2026-06-04):

| Shape | bespoke | FA2 | PyTorch | FA2 vs bespoke | FA2 vs PyTorch |
| --- | --- | --- | --- | --- | --- |
| Hq32_Hkv32_Q2048_D128 f16 | 269ms | **1.66ms** | 2.48ms | **162×** | **1.49×** |
| Hq32_Hkv32_Q2048_D128 bf16 | 275ms | **1.66ms** | 2.45ms | **165×** | **1.48×** |

With `fa2` on, the `should_use_fa2` heuristic routes the shape
correctly and baracuda **beats PyTorch by ~50%** at the standard
MHA shape. Hkv=1 (full MQA broadcast) still gets rejected by the
public `FlashSdpaPlan` — see the separate "GQA-broadcast routing
gap" entry — but Hkv=Hq plain MHA is fully fixed when the feature
is enabled.

This experiment also turned up a separate pre-existing build break:
`flash_sdpa_varlen.rs` (FA2-gated code) called `map_status` without
defining or importing it. Fixed locally (added the same-shaped
private helper used in 30+ other modules — see commit log).

**Why pre-1.0:** publishing BENCHMARKS.md with a 100× gap to
PyTorch on a load-bearing op undermines the 1.0 perf narrative —
even if the fix is "enable a feature flag." Recommendation: pick
**(c)** and document the feature requirement, OR pick **(a)** and
pay the build-cost tax. The bench evidence now backs whichever
direction you choose.

### `FlashSdpaPlan` GQA-broadcast routing gap — ✓ FIXED

**Fix** (2026-06-05, Phase 73 follow-up): `FlashSdpaPlan::can_implement`
now accepts the full-MQA-broadcast convention on K/V (shape[1] ==
num_heads with stride[1] == 0), validated via `is_full_mqa_broadcast()`
(requires stride[0] == K*D, stride[2] == D, stride[3] == 1 — i.e. a
physical `[B, 1, K, D]` buffer viewed with a broadcast H axis). The
buffer-size check uses a new `physical_span()` helper (highest
addressable offset + 1) instead of `numel()`, so the broadcast
view's `[B, H, K, D]`-advertised numel doesn't false-trigger
`BufferTooSmall`.

**Important correction to this entry's original premise** (below):
the claim that "the sm89 strided sibling already supports broadcast,
just wire the routing" was WRONG for the common head_dim.
`FlashSdpaSm89Plan`'s cp.async double-buffered kernel needs
`896*d_k + 17152` bytes of SMEM per block (f16/bf16) — ~129 KB at
d_k=128, which EXCEEDS Ada's ~100 KB dynamic-SMEM opt-in cap. The
sm89 strided sibling can only run **d_k ≤ 64**; at d_k=128 it fails
with `CutlassInternal(1001)` (cudaErrorInvalidValue at launch). The
original ROADMAP premise was discovered to be false during this fix.

`FlashSdpaPlan::run` therefore routes by SELECTED backend:

- **FA2 selected** (large shape): reinterpret the broadcast buffer
  as physical `[B, 1, K, D]` (shape[1] = 1) and call `run_fa2`. FA2
  does MQA natively (num_heads_k = 1, ratio = H) at any FA2 head_dim
  including 128. This is the common-case path.
- **bespoke selected** (small shape): route the broadcast view to
  the sm89 strided sibling, gated to `d_k ≤ 64`; clear error above.

Routing keys on the SELECTED backend (not raw FA2 eligibility)
because the caller sizes their workspace from `plan.workspace_size()`,
which only reports FA2's LSE scratch when `select` chose FA2.

Mask + ALiBi aren't plumbed — the routing errors out cleanly with
a pointer to the right alternative.

**Measured** (Hq=32, Q=K=2048, D=128 — the bench shape): broadcast
Hkv=1 routes to FA2 MQA → f16 1.68ms (**1.52× faster than PyTorch's
2.56ms**), bf16 1.49× faster. Two smoke tests cover both routes
(`..._small_sm89` D=32, `..._large_fa2` D=128). This closes the
`sdpa_gqa.rs` bench's previously-"skipped" Hkv=1 cell.

Intermediate GQA (shape[1] == H_kv with H_kv < H_q, partial
broadcast that can't be expressed as a single stride) is handled
separately by the FA2 backend's native `h_h_k_ratio` mechanism,
or by `FlashDecodingPlan` at the seq_q=1 decode path (Phase 73
follow-up's other deliverable).

---

The original analysis (preserved for record):

**Root cause** (Phase 73.3 follow-up): the public `FlashSdpaPlan`
rejected non-contiguous K/V tensors at `can_implement` ("trailblazer
requires contiguous tensors"), even though the strided sibling
`FlashSdpaSm89Plan` already supports the GQA broadcast case via the
Phase 17 template-bool `gqa_broadcast` switch. The safe-wrapper
layer didn't route to the sibling when broadcast was detected.

The `sdpa_gqa.rs` bench was the test that surfaced this — its
Hkv=1 full-MQA-broadcast case sets `stride[1] = 0` on K/V, hit
the rejection, and panicked. The bench grew a defensive skip path
that's now dead code (kept as belt-and-suspenders).

### `ConcatPlan` perf gap on KV-cache-typical shapes — ✓ FIXED

Phase 73.8 bench surfaced a 12-50× perf gap vs PyTorch on 2-input
concat at LLM-typical KV-cache shapes. **Fixed in Phase 73 follow-up
(2026-06-04)** by routing the contiguous fast path through
`cudaMemcpy2DAsync` × 2 (one call per input) instead of the
per-element coord-unravel kernel.

Root cause: the legacy `concat2_kernel` was one thread per output
cell, each thread doing N-D unravel (modulo+division per axis) +
double stride dot product, all to copy one byte. At the bench shape
8.4M threads spent all their time on arithmetic, not on memory
bandwidth.

Fix (in `baracuda_elementwise.cuh::launch_concat2`):

- Detect the all-contig case (A, B, output all have plain row-major
  strides — `concat2_is_contig` helper).
- Compute `outer` = product of dims before concat_dim, `inner` =
  product of dims after. The concat reduces to two strided block
  copies: A is `outer` rows of `ka * inner` elements, B is `outer`
  rows of `kb * inner` elements, output is the corresponding
  strided pitch.
- Use `cudaMemcpy2DAsync` for each input — driver-internal
  implementation reaches near-peak bandwidth.
- Legacy per-element kernel kept as the non-contig fallback for
  arbitrary-stride callers.

Result on RTX 4070 (re-bench, --quick):

| Shape | Before | After | Speedup |
| --- | --- | --- | --- |
| BH32_Ka2047_Kb1_D128 f32 (KV-cache decode) | 4.42ms | 338μs | **13.1×** |
| BH32_Ka1024_Kb1024_D128 f32 | 4.36ms | 297μs | **14.7×** |
| BH32_Ka512_Kb512_D128 f32 | 2.15ms | 44μs | **48.9×** |

baracuda now matches or beats PyTorch on f32 (0.84-1.15× ratio
across the sweep) — gap closed at the order-of-magnitude level
that mattered. The remaining ~16% f16 small-shape gap is launch
overhead from 2× cudaMemcpy2DAsync calls vs PyTorch's fused kernel;
not worth a follow-up.

All 8 existing concat smoke tests pass at every dtype +
non-axis-1 + non-contig pattern.

### `FlashDecodingPlan` — new op family for seq_q=1 decode — ✓ SHIPPED

Phase 73 follow-up landed a focused split-K decode kernel
(`FlashDecodingPlan`) that replaces `FlashSdpaPlan` and FA2 at the
decode regime where seq_q=1 wastes 63/64 of a 64-row q-tile.

**Algorithm:** split kernel (one block per (b, h, k_split), online
softmax within chunk) + combine kernel (one block per (b, h),
merges per-split partials). Standard Flash-Decoding (Dao 2023).

**Tier-1 scope:** f16/bf16, head_dim ≤ 128, seq_q == 1. GQA via
the explicit `num_kv_heads` descriptor field (K/V take shape
`[B, H_kv, K, D]`; kernel handles Q→KV mapping via integer
division).

**Bench results (RTX 4070):**

vs the legacy `FlashSdpaPlan` (which decode previously fell back to):

| Shape | FlashSdpa | FlashDecoding | Speedup |
| --- | --- | --- | --- |
| B1_H32_K1024 f16 | 1.31ms | 52.6µs | **24.9×** |
| B1_H32_K2048 f16 | 1.77ms | 53.3µs | **33.1×** |
| B1_H32_K4096 f16 | 4.81ms | 289µs | **16.7×** |
| B1_H32_K8192 f16 | 9.62ms | 552µs | **17.4×** |

Plus a **4×** speedup at GQA shapes (Llama-3-8B/70B/qwen2-14b
sweep) versus the MHA-SIMT baseline, because GQA cuts the KV
footprint 4-8× and the new API expresses it properly.

**WMMA experiment (v1 + v2): negative result.** Two iterations of
a tensor-core kernel were written, smoke-tested, and benchmarked
across GQA shapes. At single-batch decode the M-tile is only
25-50% utilized (group_size of 4-8 out of WMMA's M=16) and the
kernel is bandwidth-bound regardless — SIMT-GQA wins by 1.24-2.87×
at every benchmarked shape. The v2 kernel + dispatch helper stay
in the tree as documented reference with `should_use_tc → false`.
Likely worth re-evaluating only at multi-batch decode (B ≥ 8)
where the M-tile fills properly — that workload is owned by
`BatchPagedDecodePlan` (Phase 46 FlashInfer vendored).

**Commits:** `7fbcd5d` (initial kernel), `460a018` (warp-coop QK^T,
2-2.6× extra), `9327f6d` (GQA-aware API, 4× win at GQA shapes),
`89b74e1` (WMMA v2, kept as reference).

---

### Reductions perf gap vs PyTorch at small rows × small hidden — ✓ FIXED

Phase 73.3 bench surfaced PyTorch reduce_sum / reduce_max /
reduce_mean running 5-20× faster than baracuda at small (R×H ≤
2048×4096) shapes.

**Root cause** (Phase 73.3 follow-up): baracuda's `reduce_axis_kernel`
in `baracuda_elementwise.cuh` was **one thread per output cell** with
a **serial inner loop** over the reduced axis. For (R=512, H=1024)
that launched 2 blocks of 256 threads — only 2 SMs active — and each
thread executed a 1024-iteration serial reduction.

**Fix** (post-Phase-73): added `reduce_axis_block_kernel` — one block
per output cell, threads in the block cooperatively scan the row and
tree-reduce via `__shfl_xor_sync` + a 32-slot warp_buf SMEM. Functor
protocol gained `F::merge(a, b)` (distinct from `op` because Norm2's
fold embeds a square; merging two partial sums-of-squares is plain
addition). Eligibility is gated:

- `reduce_stride_x == 1` (innermost-contig in source)
- `output_numel ≤ 2048` OR `reduce_extent ≥ 2048` (otherwise legacy
  slow path already saturates SMs and wins)
- Type is shuffle-safe (f32/f64/f16/bf16/int32/int64; int8/uint8/
  int16 stay on legacy)

Bench results (RTX 4070):

| Shape (out × red) | Before | After | Speedup |
| --- | --- | --- | --- |
| R512_H1024 (512 × 1024) | 167.8 µs | 24.4 µs | **6.9×** |
| R512_H4096 (512 × 4096) | 413.1 µs | 26.9 µs | **15.4×** |
| R2048_H1024 | 105.5 µs | 81.8 µs | 1.29× |
| R2048_H4096 | 435.5 µs | 150.9 µs | **2.89×** |
| R4096_H1024 (slow-path retained) | 105.4 µs | 106.2 µs | ~1.0× |
| R4096_H4096 | 777.2 µs | 297.3 µs | **2.62×** |

baracuda now BEATS PyTorch at R4096_H4096 (297µs vs 365µs).
73 reduce-family smoke tests still pass; no correctness regressions.

Covers reduce_sum / reduce_mean / reduce_max / reduce_min /
reduce_prod / reduce_norm2 (all FP) + reduce_max / reduce_min int32+
int64. logsumexp uses its own 2-pass kernel and is untouched.

## Spec-to-roadmap audit (2026-10-24, origin/main eabec4ab)

PM task 2026-10-24 (CireSnave's idea): diff every spec / design / plan / README doc against this file and add a row for each piece of outstanding work that had none. **Docs read: 176** (every tracked `.md` outside `CHANGELOG.md`, this file, `CODE_OF_CONDUCT`, `CONTRIBUTING` and `vendor/`; 6 read-only passes; of the 84 crate READMEs and guides, 51 were read in full and 33 keyword-scanned, so a status claim in those 33 phrased without the usual keywords could be missed). The rows below are the candidates that survived a ROADMAP grep (each grep had a positive control). Several were spot-checked against the code by the author (marked "checked"); the rest carry the auditing pass's evidence and may need re-checking before work starts. **Statuses:** `open` = nothing blocks it; `held(X)` = blocked on X; `unknown` = the pass could not establish it (what it checked is in the row). **No row here has been started.** Rows marked **[CireSnave]** need his call.

**Ownership note.** `baracuda-kernelgen` and `baracuda-kernel-vocab` left this repo (`CHANGELOG.md`, alpha.79 entry); the IR, oracle and generator live in `unpopped` / `unpopped-vocab` (0.22.0). Rows that touch them are Unpopped-lane work with a Baracuda emitter side. Doc paths that still say `crates/baracuda-kernelgen/...` dangle (see SA-38).

### Seam, KISS and Fuel commitments

- **SA-1 Advertise KISC framing and recipe import in `BARACUDA_CAPABILITIES`.** held(Fuel Increment C; co-assignment of bits 34 / 35). `crates/baracuda-seam/src/lib.rs:194,205` define `SEAM_CAP_KISC_FRAMING` / `SEAM_CAP_RECIPE_IMPORT`; `BARACUDA_CAPABILITIES` (:212-217) omits both (checked). The :200-204 comment "Baracuda does not emit the recipe yet" is stale (unpopped 0.22.0 `recipe.rs` emits it; `cuda-emit/tests/contract.rs` tests `recipe_import=true`). Source: `docs/fuel-reply-kisc-framing-2026-07-15.md:56`.
- **SA-2 Retire the `[patch.crates-io] baracuda-kernels-types` path patch.** DONE (alpha.18). Removed; `Cargo.lock` has one `baracuda-kernels-types` entry (the path crate, no registry copy) and `cargo metadata --locked` passes, default and `--all-features`. Was: `Cargo.toml:259-260` had it; `docs/fuel-ask-kiss-vocab-carve-2026-07-10.md:45` says it retires once the envelope uses registry types. Re-check that nothing in the graph still needs it, then remove it.
- **SA-3 Freeze-gate abstention list (C-4) and the shared attribution vocabulary (`evaluation_precision`, `derivation_lineage`).** held(CireSnave blessing, then kiss-ref's half). **[CireSnave]** `docs/abstention-list-and-provenance-vocab-2026-07-20.md:3,48`. **Update 2026-10-25:** CireSnave blessed both documents as drafted (decision 283); `docs/abstention-list-and-provenance-vocab-2026-07-20.md` is now OFFICIAL. Still owed: kiss-ref's half of the abstention intersection.
- **SA-4 Send the FDX-successor position.** unknown (no trace of the thread). **[CireSnave]** `docs/fdx-successor-baracuda-position-2026-07-20.md:3` ("Not yet sent"); also drop the private FDX mirror once the neutral sidecar is blessed. **Update 2026-10-25: done.** CireSnave: "It shouldn't be the end of the conversation but Baracuda's input needs to be part of that conversation." Sent to KISS and Fuel; Fuel concurred and raised four gaps (inline scale, nested scale, zero-point operand, packing order), KISS answered that Classify 6.3-0012 leaves those registry-owned; the doc records the gaps. Dropping the private FDX mirror still waits for the blessed sidecar.
- **SA-5 Foreign-reader reproduction of the `cuda:` manifest (freeze-gate condition 2), and the E5 / E6 gate items.** unknown. **[CireSnave]** the external-diversity ruling is his (`docs/kiss-convergence-agenda-2026-07-20.md:118`); `docs/measurements/kiss-6.8-0017-vulkan-reproduction/README.md:17`. E5 / E6 (Fuel's recorded `relu_add` head-to-head and the external-voice decision) are held(CireSnave).
- **SA-6 `kiss-ref-diff` tolerance leg and the bincount rank-0 `const(1)` seam.** held(kiss-ref's fold-depth-scaled bound; KISS ruling 6.11 / #67). `tools/kiss-ref-diff/README.md:35-44`. CI only runs `cargo check` (`ci.yml:275`); the on-device legs wait on SA-20.
- **SA-7 Fuel-side follow-ups still owed.** held(Fuel). Audit every elementwise cell that emits `shape_rule: same_as(in0)` once Fuel's `eval_shape_rule` is on (`docs/fuel-reply-shape-rule-expression-vocabulary-2026-07-18.md:56`); reference Fuel's shared matmul role-code header if it exists (`docs/fuel-ask-matmul-attr-codes-2026-07-17.md:18`); the dispatch-table v2 populator, i.e. Fuel's `dispatch_record` / `miss_record` feed into `merge` (`crates/baracuda-kernels-bench/src/lib.rs:124`, `docs/backlog-audit-2026-08-27.md:53`); the FKC section 8 RmsNorm / FusedLinear seam advert (`docs/design/kernel-specialization.md:471`).
- **SA-8 Cross-repo golden regen (sk3 blueprint).** unknown, probably superseded by sk4-sk6 (`docs/kiss-sk3-emit-blueprint-2026-07-20.md:3`).

### IR, emitter and generator (Unpopped-owned; Baracuda emitter side noted)

- **SA-9 Layout/shape frontier.** open. Sub-spec B (output views / `write_slice`), C (rank-change `Reshape`, the im2col-GEMM-reshape Conv2D fusion), D (arbitrary / negative / stride-2 strides), multi-K-group einsum, TF32 / tensor-core `AccumSpec` variants, and a coalesced (smem-staged) transposed-rhs schedule. **[CireSnave]** (the design brief calls the contraction calls "Eric's architecture", `docs/design/2026-07-31-ir-layout-shape-design-brief.md:148`). Evidence: `cuda-emit/src/cuda.rs:3869` ("sub-spec B - not routed through the binding"); unpopped `plan.rs:926,1457`; `docs/superpowers/specs/2026-08-01-ir-layout-shape-parent-design.md:89-130`, `...-subspec-a-roles-layout-design.md:109`. **Update 2026-10-25:** CireSnave ruled to fold this list into the Unpopped union design; Unpopped decided it in `docs/ir-union-design.md` s8b (B, C, D in U6; multi-K einsum and TF32 `AccumSpec` in U7; the transposed-RHS smem schedule needs no IR change and stays a baracuda bench-gated variant). The emitter side follows U6. **Input-side strided and nested reads built (2026-12-16):** `cuda-emit` spells `View::Layout` (explicit strides, a strided slice, a zero stride) and `View::Nested` (mixed-radix modes) on the elementwise strided schedule, device-verified sm_89 (`layout_view` 3 of 3); they stay declined on a contraction operand or one with a broadcast mask. Output views (`write_slice`) and a rank-change `Reshape` are not in Unpopped 0.143.7.
- **SA-10 MULTI_OUTPUT compositions.** open. Viewed, gathered and runtime-offset multi-output, per-row-scalar RowReduce outputs, float `histogram` computed-bin scatter: the deferral messages are live at `cuda-emit/src/cuda.rs:1405,1474,1576,1883`; `docs/planning/foundational/12-ir-expansion-roadmap.md:84-95`. Also the per-op census of the "vocabulary batch" (never taken, same table).
- **SA-11 Variant-generator backlog.** unknown (the generator moved to Unpopped; `WorkClass` / `STRUCTURE_KEY_VERSION` have 0 hits here). `docs/planning/foundational/11-variant-generators-backlog.md:31-51`: cross-pass materialize-vs-recompute, packed Tier-A transcendentals, grid-stride ILP unroll, WorkClass-driven schedules, occupancy-aware launch config, and `InnerContig` vectorization (a key change, Fuel-visible, propose-first); remaining audit round 3 and the queued `ncu` counter profiling (:135-141, :199).
- **SA-12 Wire `HalfArith::ViaF32` into the emitter (sm_61 part c).** DONE (alpha.20): `bodies_pack` declines packing when `plan.half_arith()` is `ViaF32`; test `f16_on_sm61_computes_via_f32_not_packed_half2` (mutation-checked). Not run on an sm_61 device. Was: unblocked. `half_arith_for` is published in unpopped 0.22.0 (`plan.rs:309`); `git grep half_arith` in `crates/` finds nothing while `__half` has 113 hits in `cuda-emit/src/cuda.rs` (checked). `docs/sm61-nvrtc-toolkit-selection.md:73`.
- **SA-13 sm_61 through latest, "Phase B".** open, partly done (#151 `NvrtcCompiler::new(TargetId)`, #155 `BARACUDA_NVRTC_PATH` and toolkit selection). Hardware now exists (CireSnave 2026-10-30: one P40 installed, a second ordered); design note `docs/sm61-p40-design.md`. sm_61 MMVQ via `__dp4a`: portable in principle, blocked by board 307 (no build-matrix change until ruled). Remaining: (hardware-free, blocked on a CUDA 12.9 NVRTC on the dev box) compile a sample of emitted kernels for `sm_61`/`sm_70`/`sm_75`; (needs the P40) run them on device; host NVRTC 13.x rejects sm_61, 12.9 is needed, survey sm_70 / sm_75 / Blackwell `cuda:sm100` and check `unpopped::generate()` does not gate unknown targets. `README.md:453`, `docs/sm61-parse-emit-gap-analysis.md:194-224`. Tracked nowhere in this file before (0 hits for `sm_61`).
- **SA-14 Optimizer soundness before any non-CUDA backend runs it.** unknown (code in Unpopped). Audit every optimizer rewrite for dependence on C arithmetic semantics (`const_lit`), the six Backend-trait gaps and warp-32 (`docs/design/2026-08-06-unpopped-extraction-plan.md:100-116`).
- **SA-15 Shape-oracle remainders.** held(Fuel / KISS). `contract.rs` `shape_rule` emit for non-elementwise ops (Fuel evaluator); the `Dims` / `WithDim` encoder (KISS #80 / #86; unpopped-vocab `shape_expr.rs:378,418` still decline 0x0A / 0x0B); the slice / iota `ShapeRuleForm::Dim` case (open; declared at unpopped `shape.rs:339`, never constructed); Window / Im2Col / RowSort oracle retirement; oracle int8 wrap-value self-test retirement (unknown; unblocked since kiss-ref-core 0.4.0 `eval_recipe_int`). `docs/superpowers/specs/2026-07-23-shape-oracle-design.md:186-190`, `...-oracle-kissref-consolidation-design.md:144`, `docs/superpowers/plans/2026-07-28-oracle-kissref-consolidation.md:271`.
- **SA-16 Integer split-K perf variant.** open (weak evidence). `docs/superpowers/specs/2026-07-29-int8-reductions-design.md:64` ("log the decline, don't silently cap"); `cuda.rs:3958-3972` declines split-K for fused-bias and batched cells, but no int-specific decline or log was found.

### Tests, CI and device lane

- **SA-17 Silent-skip follow-ups.** open. The "tolerant" no-assert tests (`crates/baracuda-driver/tests/wave18_smoke.rs` has 1 `#[test]` and 0 `assert`, checked; `wave28` and `baracuda-runtime` `wave5` unchecked) and the tautological-assertion audit, both "sweep separately" in `docs/superpowers/plans/2026-08-08-silent-skip-migration.md:58-63`. **Partly done (alpha.24):** `wave18_smoke` and `wave5_smoke` now assert (device-verified sm_89); `wave28_smoke` left as is, its `unwrap()`s on device calls are the assertion. **Audit pass 2026-10-31 (alpha.69):** over the 3501 `#[test]` fns at `origin/main`, a same-file call-graph scan (a test counts as asserting if it, or a same-file helper it calls, has an `assert*` / `panic!` / `require!` / `unwrap` / `expect` / `?`) left 28 that reach none. Read by hand: 7 were probe tests that printed on both outcomes and could not fail (`cufile`, `cutensor`, `cvcuda`, `nvcomp`, `cupti`, `nvjitlink`): now declared skips via `require_optional!`; 2 asserted nothing under a name that claimed otherwise and were removed (`column_parallel_rejects_indivisible_out_features`; `ring_attention_multi_rank_scaffold`, whose multi-rank plan is tracked under SA-21: spawn `world_size` ranks, share a `UniqueId`, run `RingAttentionPlan::run` per rank, compare against `FlashSdpaPlan` on the full K/V); the rest are deliberate compile-time checks (symbol-resolution fn-pointer tests, trait-bound and alias checks) or helper-defined-elsewhere cases. NOT audited: tests that assert something vacuous (a tolerance that cannot fail, a branch that swallows the failure: the `baracuda-nvjitlink` `link_ptx_to_cubin` case was fixed in alpha.73 (device-verified sm89); others remain unfound), and the scan cannot see helpers defined in other files. **Pass 2 (alpha.74):** scans over `crates/*/tests` found no `assert!(true)`, self-equality or `ok || err` assertions, no `Err(_)` swallows beyond one sound sweep, and every `Option` bring-up helper routes through `require!` / `require_optional!`; the largest declared tolerance is 128.0. One loose bound found and fixed: `roi_align_full_image_f32_smoke` compared to quadrant means with tolerance 4.0 (a left/right swap passed); it now pins the exact torchvision-convention values at 1e-4 (device-verified sm89). Loose inline `.abs() < N` bounds not yet read: only the 3 hits with N >= 0.1 were; the rest is unaudited. The tautological-assertion audit is therefore half done. **Pass 3 (alpha.84, main 46b528d5):** all 158 inline `.abs() < N` hits in 671 `crates/*/tests` files read. Sound: epsilon multiples, `v.abs() < 0.05` input conditioning, RNG statistics. One loose bound fixed: `histogram_f32_basic` +-5 -> +-1 (measured counts 100 x6, 101, 99, 101, 99; device-verified sm_89). NOT covered: bounds written as `abs_diff`, `max_err < N` or helper-taken tolerances, and `assert!(x < N)` forms that do not use `.abs()`. **Pass 4 (main c718c39f):** grep of `abs_diff` / `max_err`-style bounds in `crates/*/tests` (30 hits; the loose-looking ones read): epsilon multiples and 1-ulp bounds are sound. `mamba1_block_smoke` / `mamba2_block_smoke` checked only `x + y_ssm`, which an all-zero SSM output passes; both now assert `y_ssm` is non-zero. Still not covered: other `assert!(x < N)` forms and tolerances passed into helpers. **Passes 5 to 11 (2026-12-11):** tests strengthened so a zeroed output fails. Method: zero each downloaded buffer in the `baracuda-kernels` test files that have a `copy_to_host(&mut x)` download, and for tests comparing two device outputs zero only the output under test, then run on sm_89 (driver 621.47). Tests that still passed were fixed (non-zero inputs, tighter checks, non-zero starting buffers) and now pass as written and fail with the output zeroed; the kernels pass. Left as-is: refusal, plan-selection and host-only tests that compare no output, zero-count and zero-expected cases, and `cusolver_ffi_smoke` (status and `info` only). **Pass 12 (2026-12-12):** every `copy_to_host` in the `baracuda-kernels` tests has the `copy_to_host(&mut x)` form, so no download is written another way. Re-run zeroed on sm_89 (driver 621.47): the 120 kernels files with no saved log, and all of `baracuda-cutlass` (ozaki with `ozimmu`), where no test that compares output passed. Strengthened in `baracuda-kernels`: the CTC backward invariant, the fully-masked-row audit, and two fused linear cross-entropy tests; the two-output SDPA and FA2 comparisons fail with only the output under test zeroed. NOT covered: crates other than `baracuda-kernels` and `baracuda-cutlass`. **2026-12-12:** `cusolver_ffi_smoke` (13 tests) checked status and `info` only; each now also checks the defining identity of its result (13 pass on sm_89, driver 621.47; all 13 fail when the downloaded results are scaled by 1.001). **Pass 13 (2026-12-12):** the other crates, downloads of the `copy_to_host(&mut x)` form zeroed (sm_89, driver 621.47). Fixed: `cufft` strided comparison, 12 `ozimmu` tests, `kernels-bench` `smemrow` gate, `transformer-engine` E4M3 saturation, and `runtime` `stream_write_value_32` (silent skip, now declared). NOT covered: tests that skip on this box (`cudnn`, `cutensor`, `cufile`, `megatron`, `nccl`, `nvcomp`, `nvimagecodec`, `runtime` `stream_write_value_32`), `cuvs` (ran 0 tests), `tensorrt-builder` (needs `shim`), and downloads written any other way. **2026-12-12 (other download forms):** searched `crates/*/tests` outside `baracuda-kernels` / `baracuda-cutlass` for async copies, raw `cuMemcpyDtoH` / `cudaMemcpyAsync` and mapped-memory reads. With the device-to-host copy disabled, the 8 `driver` / `runtime` tests that use the async or raw forms (`graph_smoke` 3, `wave7_smoke`, `wave8_smoke`, `runtime_extras_smoke` 2, `runtime` `wave1_smoke` `mempool_roundtrip`) all fail; restored, they pass (sm_89, driver 621.47). No change needed. Managed and pinned readbacks already start from values that differ from the expected ones (read, not mutated). Still NOT covered: the skipping, zero-test and `shim` crates above. **2026-12-13:** `nvimagecodec` and `tensorrt-builder` (`shim`) run here now; downloads zeroed on sm_89 (driver 621.47). Only the two tiny decode tests passed with their output zeroed; both now assert the pixel. Every other test that passed compares no output. Still NOT covered: `cudnn`, `cutensor`, `cufile`, `megatron`, `nccl`, `nvcomp`, `cuvs`. **Pass 14 (2026-12-28):** `assert!(x < N)` forms and tolerances passed into test helpers read in `crates/*/tests` (pattern search). The FP8 round-trip bounds in `baracuda-transformer-engine` were looser than the formats allow and are now the nearest-rounding bounds (measured on sm_89: worst 5.84% E4M3, 10.85% E5M2); the others read are set by element precision or sit beside a stronger check.
- **KISS-OPS-6.13-0010/-0011 window geometry.** fixed (alpha.77, host-only, NOT run on device). Audit: Fuel's seam `OpAttrs` has no window attrs, so `baracuda-cuda-seam` neither produces nor reads them. `baracuda-kernels` pool plans (no dilation) were safe on -0011 but used a truncating extent; `Im2ColPlan`/`Im2Col1dPlan` accepted the KISS counterexample. Both fixed via `window_axis`. Open: Unpopped's `validate_window` checks only `2*pad <= D`, so the emitter's `have==0`/`cnt==0` arms are reachable at d>1 and the emitter cannot enforce it (extents are runtime args); routed to Unpopped. conv, conv-transpose, lp_pool still use the truncating form.
- **SA-18 Rustdoc gate on the rest of the workspace.** fixed (alpha.23): CI now runs `DOCS_RS=1 cargo doc --locked --no-deps --workspace --keep-going`. Measured before the fix at origin/main ec066386 with the same command: 172 errors, 23 crates failing (unresolved intra-doc links, public docs linking private items, one function/module ambiguity); after: exit 0, 0 errors. Not covered: feature-gated docs beyond the existing cuvs step.
- **SA-19 Workspace-wide `*.cu` LF rule.** DONE (alpha.19). `*.cu text eol=lf` added; 496 tracked, all `i/lf`. Was: `.gitattributes` only has the `goldens/*.cu` path and the vocab manifest (checked) while 496 `.cu` files are tracked; the extraction plan says the rule must match `*.cu` workspace-wide (`docs/design/2026-08-06-unpopped-extraction-plan.md:142`).
- **SA-20 Register a device runner for the public repo.** held(CireSnave board 241). **[CireSnave]** `docs/DEVICE-TESTS.md:19`. This file mentions board 241 only for CodeRipper; the lane itself is the bigger casualty: `device-tests.yml` is `skipped` on every run, `device-tests-kernel-features.yml` has never run (57 files / 263 tests unverified, `docs/UNVERIFIED-HARDWARE.md:59`), and the per-library inventory step (NCCL, cuDNN, TensorRT, cuVS, nvImageCodec, cuTENSOR, nvCOMP, NPP; :30) and the silent-skip ran-count verification (plan :48-55) all wait on it. **Update 2026-10-25:** CireSnave is setting up the laptop GPU runner for baracuda; the device-test workflow is adapted after he reports.
- **SA-21 Multi-GPU, NVSHMEM and cuFile tests.** held(2+ GPU hardware; the dev box is 1-GPU Windows). **[CireSnave]** (hardware). `docs/UNVERIFIED-HARDWARE.md:15-22`; the tests exist (e.g. `crates/baracuda-optim/tests/distributed_adam_multi_rank_scaffold.rs`). **Update 2026-10-25:** the laptop has two GPUs, the RTX 4070 and an AMD one, so tests needing two NVIDIA GPUs wait for his desktop. Per-test needs are in `docs/UNVERIFIED-HARDWARE.md` section A: none of the NCCL, NVSHMEM or cuFile tests can run on this Windows box with one NVIDIA GPU (no NCCL, NVSHMEM or cuFile library, and NVSHMEM / cuFile are Linux-only). **Two multi-rank tests deleted in alpha.69 stay OPEN here (their stubs asserted nothing):** (1) `RingAttentionPlan` across `world_size >= 2`: spawn the ranks (processes or threads with separate contexts), create a `UniqueId` on rank 0 and share it, build `Communicator::new_with_id(id, world_size, rank)` per rank, stage each rank's Q slice and K / V chunk plus the `kv_scratch` and accumulator buffers, call `RingAttentionPlan::run`, gather `y` and compare against `FlashSdpaPlan` on the full K / V on rank 0; (2) `ColumnParallelLinearPlan` / `TensorParallelContext` rejecting an `out_features` not divisible by a 2-rank `world_size` (`InvalidArgument`), which needs a real 2-rank communicator. Needs: 2+ GPUs (the CireSnave rig once it is usable).

- **SA-22 TensorRT shim compile / link / run.** held(TensorRT SDK). `crates/baracuda-tensorrt/AUDIT.md:136`; no `shim` step in `ci.yml`.
- **SA-23 NaN-payload re-measure on another `-arch` and toolkit.** held(hardware). `docs/measurements/kiss-329-cuda-nan-payload/README.md:43` (measured on sm_89, CUDA 13.3 only).

### Performance and kernels

- **SA-24 Kernel perf baseline captures.** open. First real `baracuda-bench run --report` captures (one noisy, one quiet) on this laptop: `bench-reports/` holds only its README (checked) although the tooling merged in #157-#159 and #161 (`docs/design/2026-10-09-kernel-perf-baseline-design.md:81`). Partly overlaps the quiet-box refresh row above (that one is the PyTorch rollup). held(CireSnave): the desktop RTX 4060 run (:85) and the re-run when his P40s are installed (:88). **[CireSnave]** **Update 2026-10-25:** CireSnave authorized the laptop captures (one noisy, one quiet); he schedules the quiet window, so ask the PM before it. **2026-12-12:** noisy capture recorded (`bench-reports/dev-laptop-4070/2026-12-12-noisy.json`, 12 cells, sm_89, driver 621.47); a second noisy capture was recorded 2026-12-23 (`bench-reports/dev-laptop-4070/2026-12-23-noisy.json`, 12 cells, run took about 10 s; exe sha256 `94bddf7d...5bc1` built from `8761ee2f`; CPU 9-20 percent from other VMs, 14 other GPU processes, power plan Balanced, so it is not quiet); a quiet capture is still owed and needs the WSL and Docker VMs idle.
- **SA-25 `BENCH-sm89.md` was all placeholders.** placeholder half DONE (file deleted, both READMEs point at `BENCHMARKS.md`); Conv2d half: forward picker landed OPT-IN in alpha.45 (`with_fw_algo_picker`); forward measurement landed in alpha.62 (`tests/conv2d_picker_measure.rs`, RTX 4070 Laptop sm_89, f32): picker 1.4-2.0x faster on 3x3 (algo 6 Winograd on 64ch 56x56, algo 1 elsewhere) and 7x7 s2, 6x SLOWER on 1x1 256->64, so default-on stays OFF until the picker avoids that case or measures instead of trusting the heuristic; backward heuristics and half-precision measurements stay open. Conv2d is pinned to `CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM` (`conv2d.rs:230`, "perf-tuning follow-up"): add an algorithm picker / Winograd for 3x3 stride 1 (:130).
- **SA-26 int8 GEMM `cp.async` pipelining.** done for the four `gemm_{s8,u8}_rrr_sm80{,_bias}` kernels (2026-12-13): A and B are staged with `cp.async`, the next K-tile in flight, B transposed in shared memory; unaligned or partial tiles take a scalar path. Device-verified sm_89, driver 621.47 (`int8_rrr_smoke`, 22 of 22). Old against new, `gemm_s8_rrr_sm80` only, RTX 4070 Laptop, not a quiet machine, best of 15: 4.7x to 5.2x on three aligned shapes, 2.05x at m=1, 1.01x with misaligned bases; output bytes identical in 2240 shape / padding / offset cases. Still open: sm_89 mma / fp8 shapes were never surveyed (`docs/measurements/ptx-importer-headroom/README.md:174`), and `baracuda-kernels-bench` times only the CUTLASS RCR int8 path.
- **SA-27 Tile-based MMQ matmul (int8 tensor cores) and the per-arch MMVQ-MMQ crossover.** held(board 307): the integer-dot GGUF kernels were removed on 2026-11-01 (87957c575), so this is not to be built. Dropped in `LICENSE-thirdparty`; no row until now (`docs/llama-cpp-technique-catalogue.md:119`). The catalogue's other unverified follow-ups (Hopper `fattn`, Ampere-vs-Ada MMQ delta, RMS_NORM + SCALE fusion, 4-wide `convert.cu`, `fattn-vec` comparison, :342-374) stay unverified.
- **SA-28 Block-reduce `warp_buf` reuse audit.** fixed (alpha.21: all six `block_reduce_*` read the result into a register and barrier before returning; race never demonstrated on device, fix verified by PTX compile only). `baracuda_smem_reduce.cuh` `block_reduce_{max,sum}_f32` return `warp_buf[0]` after the last barrier, and `baracuda_softmax.cuh:230/237` (also :278/284, :664/671, :712/718) call max-reduce and then sum-reduce on the same `warp_buf` with no barrier in between: a formal shared-memory race (warp 0 rewrites `warp_buf[0]` in the second reduction while a slow warp may not have read the first result). Shape confirmed by reading the code; **no failure has been demonstrated**. `docs/llama-cpp-technique-catalogue.md:303`.
- **SA-29 Retrofit or verify the unconsumed kernel helpers.** done (verified). `baracuda_dtype_promote`, `coord_unravel`, `hmath`, `smem_tile`, `smem_scan`, `block_atomic` and `smem_row_stager` have no includers outside themselves (control: `baracuda_smem_reduce.cuh` has 3); local copies remain in norm / attention / sdpa / moe (`docs/internals/kernel-helpers.md:65,115`). **Checked 2026-10-31 (alpha.68):** each of the seven headers, included alone from a one-line `.cu` with `nvcc -arch=sm_89 -std=c++17 -I crates/baracuda-kernels-sys/kernels/include -c` (CUDA 13.3), compiles with 0 errors (control: a file including `baracuda_smem_tile.cuh` plus an undefined call reports 2 errors; `baracuda_smem_reduce.cuh` compiles too). That proves syntax and non-dependent names only: nothing instantiates their templates, so template bodies, `sm_80` / `sm_89` paths and runtime behaviour are still unverified, and the retrofit of the local copies is untouched. **2026-12-12:** all seven are now instantiated and compile for sm_80 and sm_89 (`tools/check-helper-instantiation.py`, run by the device workflow). Fixed on the way: `smem_budget_for_arch` returned more than the per-block limit for sm_86 and sm_12x; the `hmath` transcendentals must be called qualified (noted in the header). Device behaviour of the helpers is still untested. **2026-12-12 (retrofit, dtype promotion):** 13 kernel files now take `load_as_*` / `store_from_*` from `baracuda_dtype_promote.cuh`; the PTX of the 77 `.cu` files that include a changed file is identical before and after (sm_89, CUDA 13.3). Left: the quantize, `lp_pool` and `elementwise` variants, and the other six headers have no kernel user. **2026-12-13:** the six are now launched on sm_89 and compared with host results (`tools/check-helper-instantiation.py --device`, in the device workflow). One fault found and fixed: the `float4` path of `smem_tile` load / store checked the stride but not the base pointer alignment. Not run: sm_90 / Hopper paths, NVSHMEM.
- **SA-30 `PadBackwardPlan` for Reflect / Replicate / Circular.** fixed (alpha.22): deterministic gather-adjoint `pad_modes_backward_{f32,f16,bf16,f64}` (one thread per `dx` cell, fixed summation order, f32 accumulator for halves). Reflect declines pad > extent - 1 (single-reflection contract). Device-verified on sm_89: `tests/pad_backward_modes_smoke.rs`, 12 tests, bit-exact against a CPU adjoint.
- **SA-31 mHC HyperConnection Tier 2 / 3.** in progress. Forward and backward checked at `n` = 1, 2, 3, 8, 16, 17, 31 (2026-12-13, sm_89): found and fixed wrong results for `n > 16` (`vendor/mhc/VENDOR.md`). Static-H backward DONE in alpha.70 (`select_training` / `run_backward`, device-verified sm_89, gradients match central differences; two vendored-backward defects worked around, see `vendor/mhc/VENDOR.md`). Dynamic-H forward DONE (2026-12-16, `HyperConnectionDynamicPlan`, f32, device-verified sm_89 against an f64 reference, 2 tests; shapes: n even and below 32, n*C a multiple of 8; the vendored `fast_exp` clamps logits at 20). Still open: dynamic-H backward (the vendored backward is static-H only), f16 / bf16 activations (Tier 3 DONE: code in alpha.85, device-verified sm_89 in alpha.86 - half_smoke 3/3, smoke 5/5, lib 5/5; f32 already worked), reporting the two defects to upstream (needs the PM: it is an outward post).
- **SA-32 cuVS Tier 2.** open. IVF-PQ, CAGRA, multi-GPU sharding, streaming add / remove: `crates/baracuda-cuvs/README.md:32`, `-sys` README :29; 0 source hits for `IvfPq` / `Cagra` (checked; `IvfFlat` has hits). Also decide whether `baracuda-kernels` re-exports `baracuda-cuvs` (`README.md:502`).
- **SA-33 TensorRT typed safe `Logger`, optimization-profile selection, builder crate, INT8 calibration, plugin registry.** in progress: CireSnave 2026-10-25 ruled build the whole builder crate ("Baracuda is supposed to be comprehensive so it can do anything CUDA-related any project needs...not just what we need"), one PR per row. Done: plugin registry, first slice (alpha.37: list / look up / load, built-in plugins; no Rust-written plugins yet); ONNX parser (alpha.35, 3 device tests); optimization profiles (alpha.34, build side and `setOptimizationProfileAsync`, 4 device tests); `baracuda-tensorrt-builder` foundation (alpha.33: builder, config, network with 12 layer kinds, build to a serialized plan, 8 device tests on sm_89); typed `Logger` (alpha.28, device-verified sm_89 on TensorRT 10.16.1.11, headers from NVIDIA/TensorRT v10.16, see `crates/baracuda-tensorrt/NOTICE.md`). Convolution and pooling layers: done (alpha.53), deconvolution (alpha.54) and static slice (alpha.56) gather (alpha.58), select (alpha.59) and resize (alpha.60), all device-verified sm_89. Top-k done (2026-12-12, device-verified sm_89, TensorRT 10.16.1.11, `builder_smoke` 18 of 18). Cumulative sum, scatter and normalization done (2026-12-13, device-verified sm_89, `builder_smoke` 21 of 21). One-hot, reverse-sequence and grid-sample done (2026-12-13, device-verified sm_89, `builder_smoke` 26 of 26). Non-zero and NMS done (2026-12-13), with `ExecutionContext::set_bounded_output` / `bounded_output_shape` for data-dependent outputs (device-verified sm_89, `builder_smoke` 29 of 29). Rust-written plugins, first slice, done (2026-12-13: `CustomPlugin`, `register_plugin`, `Network::add_plugin`; `Float` only, no workspace, shape inputs or in-place; `builder_smoke` 30 of 30). Rust plugins: workspace memory, element types other than `Float`, shape inputs and in-place output done (2026-12-15, `builder_smoke` 34 of 34 on sm_89). INT8 calibration done (2026-12-16, `BuilderConfig::set_int8_calibrator` with an `Int8Calibrator` trait; `int8_calibration` 1 of 1 on sm_89, TensorRT 10.16.1.11; TensorRT derives and caches the scales, the cache is opaque to this crate). Left: further layer types as consumers need them. `baracuda-tensorrt/src/lib.rs:146` takes a raw `trtILogger_t` (`AUDIT.md:150-158`). **[CireSnave]** for the `baracuda-tensorrt-builder` scope.
- **SA-34 nvImageCodec encoder and batch / GPU-resident batch decode** (JPEG2000 / WebP / BMP / DICOM specifics). in progress. Done 2026-12-13: single-image JPEG / PNG encode (`Encoder`), and the decode status query and `Future` hardened (device-verified sm_89, nvImageCodec 0.10.1, Windows). Also 2026-12-13: batch decode and encode, JPEG2000 / WebP / BMP output, `Context::primary`; buffers must be in the primary context. Also 2026-12-13: lossless TIFF encode, uncompressed or LZW. Also 2026-12-13: planar RGB decode output (`Image::new_planar_rgb8`, merged in #524, 2026-12-15). No open item remains: DICOM is a container nvImageCodec does not parse. `crates/baracuda-nvimagecodec/README.md`.
- **SA-35 Rename `Error::CutlassInternal` to `KernelInternal` and move `Error` into `baracuda-kernels-types` before 1.0.** done. `ARCHITECTURE.md:401`; `CutlassInternal` appears in 110 files, `KernelInternal` in none (checked). **Done in alpha.72** (PM ruled option B: one breaking PR; `baracuda_cutlass::Error` stays as a re-export). Marked Breaking, no second-number bump while the line is alpha.

### NVIDIA emitter proof owed (from Unpopped's union measurement, 2026-12-12)

Unpopped counts these 39 survey rows Done (the IR expresses them and the checker accepts them) although its reference interpreter does not run all of each one. By CireSnave's decision of 2026-12-12, proof on real NVIDIA hardware is owed by the NVIDIA emitter and tracked here. Recording only: it is not ranked, and a row listed here is not shown to behave correctly on hardware. Row numbers are those of Unpopped's per-survey evidence files.

- **SA-52 Hardware proof owed.** open.
  - Proved on sm_89 (driver 621.47, 2026-12-13): CUDA 38 (`tests/mma_sync.rs`); CUDA 46, `cp.async` part only (`tests/cp_async.rs`: 4/8/16 bytes, `.cg`, L2 prefetch, `src-size` zero fill; bulk and tensor copies need sm_90+); CuTe 52, `mbarrier` init / arrive / wait only (`tests/mbarrier.rs`). The other CUDA rows have no full lowering to prove (row 20: only the full-mask collective is emitted).
  - CUDA: 13 persistent kernels, stream-K, work stealing; 20 syncwarp with a member mask; 38 2:4 structured sparse mma; 46 bulk and tensor copies, prefetch, reduce-copy; 48 tensor maps, device-side replace; 70 atomic load/store with orders and scopes; 90 special registers; 91 nanosleep, clock.
  - CuTe: 21 cache/evict hints, memory ordering on load/store; 28 thread/block/cluster/warp identity, smid; 49 CTA barrier, named barriers, masked warp sync; 51 cluster arrive/wait/relaxed, ids, DSMEM; 52 mbarrier operations incl. peer arrive; 57 cluster launch control, persistent and stream-K schedulers.
  - CUTLASS: 9 stream-K; 49 tensor-map im2col descriptors; 50 conv stream-K / split-K; 57 cluster launch control try_cancel; 59 two-SM UMMA; 62 tensor-map load/store, box, swizzle; 64 tensor-map reduce-add store, L2 prefetch; 88 pipelines (tensor-map async, mbarrier, producer/consumer).
  - Mojo: 2 lane, warp, SM ids; 5 cluster launch control, persistent kernels, PDL; 14 syncwarp(mask); 24 cluster reduce/gather, cluster shared memory, cluster sync; 30 two-CTA MMA with multicast; 35 tensor-map tile types, swizzle, pipeline state.
  - Slang: 11 coherent / volatile qualifiers; 22 clustered and multi-prefix wave ops; 29 `Atomic<T>` with memory orders; 56 shader clock.
  - ThunderKittens: 9 global layout with tensor-map bundle; 25 out-of-bounds zero fill on tensor-map loads.
  - Triton: 9 cache modifier, eviction policy, volatile; 11 tensor descriptors load/store; 29 atomic load, store, poll; 30 descriptor reducing store; 51 persistent kernels, stream-K, CLC.

### Parser/emitter ownership (CireSnave ruling 2026-10-24)

CireSnave, verbatim (relayed by the PM): "Our Baracuda project was already handed the job of maintaining the parser and emitter for CUDA. I'm thinking it would make sense for Baracuda to also maintain the CUTLASS parser and emitter since Baracuda already has CUTLASS code as part of their project." Baracuda owns the CUDA **and** CUTLASS parser + emitter for Unpopped. Unpopped is surveying and designing its IR first (full union); the module interface comes from its design doc.

- **HOLD (CireSnave 2026-10-28, via the PM): no new CUDA parser or emitter FEATURES** (new ops, schedules, idioms, trait items, new parsers such as SA-40) until the Frontend/Backend seam is settled with Slang's requirements in (Fuel writes docs/SLANG-SEAM-REQUIREMENTS.md; the Unpopped lane reviews trait shapes). CireSnave, verbatim: "If we shouldn't be writing code for Fuel's Slang parser and emitter then we probably shouldn't be writing code for Baracuda's CUDA parser and emitter yet either, should we?" Allowed: bug fixes, the planned dedup (SA-42), docs and tests of existing behaviour, and anything our own kernels need that does not touch the trait shapes.
- **SA-40 CUTLASS parser.** held(Unpopped IR design doc: module interface). New work, no design yet; sibling of `baracuda-cuda-parse`. Do not start before Unpopped publishes the interface.
- **SA-41 CUTLASS emitter.** held(Unpopped IR design doc). Ruled by the PM 2026-10-25 (option c, relayed): emits CUTLASS C++ source (template instantiations + EVT) for IR nodes that map to a CUTLASS collective, raw CUDA otherwise; `baracuda-cutlass`'s runtime wrapper stays as is. Module interface comes from Unpopped's design doc.
- **SA-42 Hand over the CUDA parse half still in Unpopped `convert.rs`.** held(Unpopped). The KISS registry repoint landed (KISS#514, merged 2026-09-25) and `baracuda-cuda-parse` 0.24.0 already holds the CUDA slice; remaining: Unpopped deletes its copy from `convert.rs` (0.30.0, its publish held), then we repoint `baracuda-cuda-emit/tests/convert.rs:13` to `baracuda_cuda_parse::CUDA` and move cuda-parse + cuda-emit to the new major.minor.
- **SA-43 Spell `Fma` in the CUDA emitter (Unpopped 0.23.0, breaking).** fixed (alpha.25): `__fmaf_rn` / `__fma_rn`, one rounding; f16 / bf16 decline. Device-verified sm_89 (`baracuda-cuda-emit/tests/typed_exprs.rs`, vs the Unpopped oracle). Tracking Unpopped#112/#113.
- **SA-44 Spell `Cast` / `Bitcast` in the CUDA emitter (Unpopped 0.24.0, breaking).** fixed (alpha.25): round-mode conversion intrinsics, float to integer saturating with NaN to 0, `ClampFinite`, `__*_as_*` bitcasts; pairs outside the v1 table decline. Device-verified sm_89 (same test file). Not yet covered: half / fp8 / sub-byte endpoints and packed values (Unpopped's later slices). Tracking Unpopped#112/#113.
- **SA-45 25 `baracuda-cuda-sys` runtime loader entries name symbols absent from `libcudart`.** fixed (alpha.40, Breaking). Decision: delete, not re-point. VMM, multicast and green contexts exist only in the driver API and `baracuda-driver` already has `vmm`, `multicast` and `green`; `cudaLaunchKernelEx` became the exported `cudaLaunchKernelExC` and now works (device-verified sm_89). Original finding follows. Found by SA-17 (alpha.24): `cudaMemCreate`, `cudaMemMap`, `cudaMemUnmap`, `cudaMemAddressReserve` / `Free`, `cudaMemSetAccess` / `GetAccess` and the rest of the VMM set, `cudaMulticast*`, `cudaDeviceCreateGreenCtx` and the green-context set, and `cudaLaunchKernelEx` are not exported by `cudart64_13.dll` (checked on CUDA 13.3 with positive controls: `cudaHostRegister`, `cudaMallocMipmappedArray`, `cudaProfilerStart` and `cudaLaunchKernelExC` ARE present). VMM, multicast and green contexts are driver-API only, and `cudaLaunchKernelEx` is a header inline over `cudaLaunchKernelExC`. So the `baracuda-runtime` `vmm`, multicast, green-context and `launch_ex` wrappers cannot work, and their device tests (`vmm_end_to_end`, `launch_ex_basic_vector_add`) declare-skip. The pinned list is `KNOWN_UNRESOLVABLE` in `crates/baracuda-runtime/tests/wave5_smoke.rs`. Decide: re-point the wrappers at the driver API (the `baracuda-driver` versions exist) or delete them.
- **SA-46 Spell `Qualified` in the CUDA emitter (Unpopped 0.25.0).** DONE for the plan layer at f32 / f32s, f64, f16 and bf16 (2026-12-11; half takes a rounding mode only, no `Fma`): a rounding mode is the intrinsic that carries it, `ftz` flushes operands and result, `approx` uses the PTX fast form for `Sqrt` / `Rsqrt` / `Recip` / `Exp2` / `Log2` and `__cosf` (`Div` stays exact: `div.approx.f32` does not cover divisors above 2^126). Device test `baracuda-cuda-emit/tests/typed_exprs.rs`, sm_89. OPEN: the kernel layer still declines. History: queued. `ScalarExpr::Qualified(Box, Numerics{round, ftz, approx})` over `QualOp{Add, Sub, Mul, Div, Fma, Sqrt, Rsqrt, Recip, Exp2, Log2}`, seam `Lowering::qualified`. The emitter must decline until spelled and never drop the qualifier (`__fadd_rd/ru/rz`, `add.rz.f32`, `mul.ftz.f32`, `div.approx.f32`). Approx results must stay within 4 ulp (Log2 absolute floor 2^-20) via `unpopped::numerics::approx_within`; worse is a finding, not a loosened bound. Spec: Unpopped `docs/ir-numerics-qualifiers.md`, tracking Unpopped#112. Same recipe as SA-43/44; device-verify on sm_89.
- **SA-47 Half-compute elementwise bodies: compute in f32, round once.** held(MathFidelity / FMA ruling R1.11). The f16 / bf16 elementwise emitters use native `__half` / `__nv_bfloat16` infix arithmetic, so every operation rounds to half, while the IR's meaning (`unpopped` `Compute::of(F16) == F32`) is f32 compute with one rounding at the store; a literal operand is declined since alpha.39 because `__half + 1.0` does not compile. Option C (ruled later): `__half2float` on loads, f32 body with `1.0f` constants, one `__float2half` at the store. Also open: constants in float-accumulator half contexts (f16 row-reduce epsilon `rsqrtf((r0 + 1e-5))`) are still double literals; measured-later (expected effect after the cast to half: tiny). Evidence: `tests/half_const_compiles.rs`, CHANGELOG alpha.39.
- **OPS-011 CLI basics (CodeRipper).** done (alpha.46). `kernelgen` / `xtask` / `tools/kiss-ref-diff` now answer `--help` / `--version` and reject unknown flags with exit 2 (kernelgen wrote 74 files on any argument; kiss-ref-diff launched the device run). Open: `baracuda-bench` (nvcc, not measured); the examples `cufile_gds_copy` / `cutensor_matmul` / `cvcuda_resize_pipeline` / `nvcomp_lz4_roundtrip` need CUDA libs / Linux and are already `publish = false` (package `baracuda-examples`): allowlist with that reason on the CodeRipper side.

### Provenance, docs and low-priority

- **SA-36 Upstream licence asks.** The two LICENSE asks are DONE: PM-approved and filed 2026-10-24 from the bot account, https://github.com/guoqingbao/attention.rs/issues/117 and https://github.com/guoqingbao/cudaforge/issues/13 (`PROVENANCE.md` 3b); held(the upstream maintainer's reply). G-CUTLASS-1 (NOTICE SKU text) and G-FI-3 (`fastdiv.cuh` / `VENDOR.md`) done 2026-12-12.
- **SA-37 Re-audit `OP-MATRIX.md`.** done 2026-12-12. Its header still says "re-audit for alpha.78-84 deltas" and a dozen rows contradict the code (see SA-38). **Update 2026-10-25 (partial):** six `OP-MATRIX.md` rows were re-checked against `origin/main` and fixed (`RepeatPlan` bf16, `InterpolatePlan` half dtypes, `ArgsortPlan` multi-block radix above 1024, adaptive pool shipped, strided siblings shipped for all 7 ops, header version); the CTC and SDPA-GQA rows were already correct. **Update 2026-10-31 (coverage, alpha.65):** 37 of the 293 `pub struct *Plan` types in `baracuda-kernels` had no row (or stem mention) in `OP-MATRIX.md`; a closing section now lists them from their doc comments (not re-measured). The existing rows' backend / dtype / shape cells are STILL not re-audited for alpha.78 onward. **Update 2026-12-10:** dtype cells re-read from source at `a1d0a653` and fixed for the indexing (gather to masked-fill), segment and msort / unique rows, plus the pad, SDPA-backward and CTC notes. The Image table was fixed after #507. The dtype cells of the other tables were then compared with the element kinds each plan source names (heuristic, at `f7fdc537`; the `GemmPlan`, `BatchedGemmPlan` and `GroupedGemmPlan` rows were not compared): one fix, the duplicate `AffinePlan` rows. Still not re-audited: backend, shape and BW cells generally. **Update 2026-12-10 (backend / BW, at `26e19d03`):** a script compared Backend and BW cells with each plan source; fixed the Backend of `BatchedQrPlan` (cuBLAS), `BatchedQrMaterializePlan` and `BatchedOrmqrPlan` (bespoke) and `BatchedOrmqrWyPlan` (bespoke + cuBLAS); the BW cells showed no mismatch (existence of a backward path only). Still not re-audited: the shape cells, beyond the numeric limits of the sort, top-k, sparsemax, FlashAttention, N-D FFT, int4 / binary GEMM, RoPE, SVD, least-squares, batched QR (added the missing `m ≥ n`) and `Triu` rows. **Update 2026-12-10 (shapes):** the remaining shape cells were compared with each plan's validation code or shape-limit docs and the Cholesky, QR, ormqr, batch / group / instance norm, N-D FFT (rank 1-3, not up to 4), `EmbeddingBag` and quantize rows were fixed; the stale dtype docs in `linalg/qr_batched.rs` and `linalg/ormqr_batched.rs` too. Still not re-audited: Notes cells, and the `GemmPlan` / `BatchedGemmPlan` / `GroupedGemmPlan` dtype cells. **Update 2026-12-11 (read from `baracuda-cutlass` source, not run):** the three GEMM rows fixed: `BatchedGemmPlan` and `GroupedGemmPlan` are `{f16, bf16}`, `Rcr`, `Identity` only (grouped has one schedule mode, not three); `GemmPlan` f64 defaults to CUTLASS and low-M f16 / bf16 to cuBLAS. Still not re-audited: the other Notes cells. **Update 2026-12-12 (Notes):** the Notes cells that name op kinds, modes, FFI symbol counts or limits were checked against source and fixed (unary / binary kinds and backward gaps, `UnaryParamPlan`, `BinaryParamPlan`, `EmbeddingBag` Max, interpolate and dynamic-range modes, batched GGUF MMVQ widths). Not checked: performance figures and the closing alpha.65 coverage section. **Update 2026-12-12 (coverage section):** its rows were checked against plan source and fixed (dtypes, features, limits; `EmbeddingBagMax` backward and `HyperConnection` backward were stated wrongly). Left: performance figures, and dtype cells and shapes named in none of these passes. **Closed 2026-12-12 (at `fdd640ce`):** the remaining `FP-family` dtype claims were compared by text search with each plan's dtype gate or dispatch (no mismatch found; not run). Performance figures are dated measurements and need a benchmark run, not a re-read; they are not part of this row.
- **SA-50 Crate metadata the R5 dry-run flagged.** DONE in alpha.66 (releaseant's `docs/R5-ADOPTION-DRYRUN.md`, item 8): `README.md` + `readme =` on `baracuda-cuda-emit`, `-cuda-parse`, `-cuda-seam`, `-cuda-vocab`, `baracuda-seam`; `keywords` / `categories` on the first four. NOT changed: `rust-version` is missing on 67 of 73 crates on purpose (scoped MSRV, root `Cargo.toml` l.7-18).
- **SA-49 Conv2d algorithm measurement gap (SA-25 follow-up).** open. alpha.62 measured the forward picker against the pinned `IMPLICIT_GEMM` on ONE device (RTX 4070 Laptop, sm_89), f32 only, five shapes, one run (`tests/conv2d_picker_measure.rs`). Unmeasured, and needed before any default flips: (1) f16 and bf16 forward: MEASURED in alpha.64 and again, with the GPU clock held, in alpha.91: picker at or above 1.0x on 1 of 13 shapes per half dtype, loses most; stays opt-in; (2) backward-data and backward-filter, which stay pinned to `ALGO_1` with no picker; (3) other GPUs (a second sm_89 part, sm_80 / sm_90 when reachable, the RTX 4060 and P40 on CireSnave's rig once usable); (4) MEASURED alpha.91 (`docs/conv2d-picker-measurements.md`, replacing the low-clock alpha.90 numbers): f32 picker wins 9 of 13 shapes and loses four 1x1 shapes (0.18x, 0.80x, 0.57x, 0.65x); dilated 3x3 wins 1.3-1.4x in f32 and loses in bf16; whether a guard or a timed pick (`cudnnFindConvolutionForwardAlgorithm`) fixes it is untested; (5) repeat runs MEASURED (3 samples, min/median, 500 ms busy warm-up; the GPU idling to P8 between runs was baracuda#324's cause), a release-profile run was done 2026-11-06 on main 094932d1 (twice; `docs/conv2d-picker-measurements.md`, last section): 29 of 39 rows reproduce within 25%, f16 / bf16 still lose on most shapes, the f32 3x3 / dilated wins hold, the pinned times moved between profiles and the cause was not established, so the warm-up result is neither confirmed nor shown to be an artefact; still open: pre-filled-buffer variant. Exit: a table per dtype and device in `BENCHMARKS.md` and a default-on / stay-off decision. **Backward measured (lane baracuda, 2026-12-16):** `tests/conv2d_bwd_measure.rs`, RTX 4070 Laptop sm_89 driver 621.47, algorithms 0..5 vs pinned `ALGO_1`, f32 and f16, 10 shapes; results in `docs/conv2d-picker-measurements.md`; one device, no default flipped.
- **SA-51 Restored float-activation GGUF MMVQ device verification.** DONE 2026-11-02 (main `173d1a71`, alpha.82; recorded in alpha.83, RTX 4070 Laptop sm_89): 25 of 25 tests passed across `gguf_mmvq_smoke` (2), `mmvq_f16_bf16_smoke` (6), `mmvq_strided_smoke` (10), `mmvq_ncols64_decline` (5), `mmvq_launcher_width_decline` (2), run under `gpu-run` with `--features device-tests`. Those tests are cfg-gated on that feature and report `0 tests` without it. Not yet run: other GPUs (sm_61 / P40 blocked by board 307).
- **SA-48 Emitter-crate versions follow the Unpopped they build against.** DONE in alpha.61 (found by releaseant's R5 dry-run, releaseant#22: `scripts/publish.ps1` would throw because `baracuda-cuda-emit` / `baracuda-cuda-parse` were 0.32.0 while requiring `unpopped ^0.34.3`). #288 repointed to 0.34.3 but left both crates on 0.32.0, against CireSnave's exception (an emitter crate keeps the version of the Unpopped it works with). Now both are 0.34.11, `unpopped` / `unpopped-vocab` / `unpopped-cpu-c` / `unpopped-slang` are 0.34.11. Publish stays held (board 307); the publish-set size (73 crates) and its tooling are releaseant's and the PM's.
- **SA-38 Doc staleness sweep (the docs contradict the code).** done. Not fixed in the PR that filed it except this file; see the updates below. (a) `README.md`, `ARCHITECTURE.md`, `OP-MATRIX.md`, `docs/compared-to-*.md`, `tools/kiss-ref-diff/README.md` and most of `docs/design/`, `docs/planning/foundational/`, `docs/fuel-*` and `docs/kiss-*` describe `baracuda-kernelgen` / `baracuda-kernel-vocab` as in-tree and the workspace as `0.0.1-alpha.85` / 72 crates (it is `0.1.0-alpha.16`, 74 crates); the `seam` feature they cite is gone (`CHANGELOG.md` alpha.79 and cuda-emit 0.16.1). (b) `README.md:579-594`, `docs/UNVERIFIED-HARDWARE.md:10`, `baracuda-tensorrt/AUDIT.md:130` and `baracuda-nvimagecodec/README.md:67` say GPU tests are `#[ignore]`-gated; no `#[ignore]` attribute remains (checked: 0 line-anchored hits). (c) `OP-MATRIX.md` says `PadPlan` / `RepeatPlan` have no bf16 (they do, `pad.rs:128`, `repeat.rs:96`), the CTC finite-difference guard is dormant (it is live), SDPA backward GQA is `Unsupported` (shipped), `ArgsortPlan` is `row_len <= 1024` (multi-block radix above), `InterpolatePlan` is `{f32, f64}` (F16 / Bf16 accepted), adaptive pool is "deferred" (shipped), and there are "no strided siblings" (shipped). (d) `docs/backlog-audit-2026-08-27.md` items 81 / 82 (`PadPlan` / `RepeatPlan` bf16) and flag 3 (CtcLoss BW bug) are fixed; `docs/planning/api-freeze/README.md:234-241,292` says R3 / R5 and the ABI diff gate are pending though `:320` and `ci.yml:113-125` say built; `docs/planning/foundational/09-half2-packed-simd.md` DoD boxes are unchecked though `packed_kind` / `emit_vectorized_packed` ship; `LESSONS.md` section 8.3 (MoE-on-GGUF "assertion disabled") is fixed (`moe_gguf_smoke.rs:209`); `PROVENANCE.md:116,153-176` lists fixes as pending that sections 3b / 3c apply; `crates/baracuda-cutlass-kernels-sys/README.md:24-34` says the Bias epilogue was removed and only f16 / bf16 ship (bias, f32, f64, s8 / u8 kernels exist); `crates/baracuda-cutlass/README.md:72,94` says s4 / u4 / 1-bit are planned (`Int4GemmPlan` and `BinGemmPlan` exist); `docs/design/2026-08-20-ci-coverage-matrix.md:63` says the toolchain is unpinned (`rust-toolchain.toml` pins 1.98.0) and that no device runner exists (the workflows target one); `docs/design/loader.md:99` says re-init panics (it returns `Err`), `error-model.md:44` lists 3 `LoaderError` variants (6 exist); `spec/namespaces/cuda.md:47` says `cuda-vocab v1` is closed at 4 tokens (the seed has 13); `LICENSE-thirdparty.md:221` says FA2 is off by default (`default = ["sm80","fa2"]`); dangling links to `docs/sessions/kernel-helper-*.md` and `~/.claude/plans/...`; `crates/baracuda-kernels/README.md:160` and the `kernels-sys` README :74 say sm_90a is "stubs today" (no sm_90a kernel exists). (e) The plans in `docs/superpowers/plans/` still show every checkbox open though their work merged (see Done below). The README's "Phase 2 publish of the ~63 remaining crates" is a historical plan; the registry state was not queried. **Update 2026-10-25:** (b) fixed (alpha.27): no `#[ignore]` attribute remains and the docs now say `device-tests`; (c) fixed above; (a) the `baracuda-kernelgen` / `0.0.1-alpha.85` / 72-crate wording in the live docs (`README.md`, `ARCHITECTURE.md`, `OP-MATRIX.md`, `docs/compared-to-*.md`, `tools/kiss-ref-diff/README.md`) is fixed in alpha.50, and the dated records under `docs/design/`, `docs/planning/` and `docs/fuel-*` are left as history and annotated with a "Historical record (SA-38)" banner in alpha.51 (39 files); (d) first batch fixed in alpha.47 (LESSONS 8.3, half2 DoD box 1, ci-coverage-matrix toolchain, loader.md, error-model.md, cutlass-kernels-sys README, cutlass README); (d) second batch fixed in alpha.48 (backlog-audit 81 / 82, api-freeze R3 / R5 / gate, kernels-sys LICENSE-thirdparty FA2 default, OP-MATRIX `~/.claude/plans` link, sm_90a "stubs" READMEs); (d) third batch fixed in alpha.49 (PROVENANCE.md pending-fix wording now says sections 3a-3c applied them; the dangling `docs/sessions/kernel-helper-*.md` links were in `docs/internals/kernel-helpers.md`, now plain text because the directory is gone; the cuda.md vocab-count claim is dropped: `spec/namespaces/cuda.md` now lists 4 tokens and `unpopped-vocab 0.32.1` `ArchSku` has exactly those 4, no "seed has 13" text exists); (e) fixed in alpha.52 (status line on the four executed plans; boxes left as written). SA-38 is complete.
- **SA-39 Low value, conditional.** `baracuda-ozimmu` stream-ordered allocator bridge "if profiling shows contention" (`README.md:85` of that crate); an API knob to force the cuSOLVER `gels` QR fallback so it can be tested (`LESSONS.md:277`); the demand-driven wrapper gaps (npp, cupti, flashinfer, cudf) stay "wrap on request".

### Done (a doc still shows these open)

Shape oracle plan (PR #3; `output_shape` etc. in unpopped 0.22.0); oracle / kiss-ref consolidation (#6, #8); int8 reductions (#9; `cuda.rs:2407-2410`); layout/shape sub-spec A (#12; `operand_stride_binding` at `cuda.rs:3599`); silent-skip migration (#14, #202; `require!` in `baracuda-driver/src/test_support.rs`, 14 `require!` and 61 `require_optional!` sites); unpopped extraction plan steps 1-7 (`CHANGELOG.md` alpha.79); recipe briefs 1-4 (`cuda-emit/tests/contract.rs`); kernel perf baseline tooling (#157-#159, #161); api-freeze R1, R3 (descriptor `#[non_exhaustive]`, explicit `kernels-types` re-exports), R5 (8 deprecated items removed) and the C-ABI diff gate (`scripts/check-abi-manifest.py`, `ci.yml:113-125`); `PadPlan` / `RepeatPlan` bf16; `NvrtcCompiler::new(TargetId)` (#151) and `BARACUDA_NVRTC_PATH` (#155); the `rust-toolchain.toml` pin; `scripts/check-test-crate-locality.sh`; the cuda-vocab `generated_from` question.

## Post-1.0 (hardware-gated or follow-on)

Items that need hardware we don't have, or are natural 1.x follow-on
work. **Will not block the 1.0 cut.**

### sm_90a (Hopper async) specialization

Sibling plans for Hopper's WGMMA + async tensor cores + cluster-
launch. The sibling-plan + arch-dispatcher pattern Phase 10
established for sm_89 generalizes here.

**Why post-1.0:** no Hopper hardware on the dev box. Land once a
Hopper test machine is available.

### Blackwell forward-compat

Verify the kernel set compiles + runs on sm_100+.

**Why post-1.0:** no Blackwell hardware on the dev box.

### Sparsemax for extents > 1024

Phase 11.6 lifted the cap from 64 → 1024 via `cub::BlockRadixSort` +
`BlockScan`. Larger rows would need a multi-block / global sort
pipeline. **Low priority** unless a use case shows up.

### CTC bespoke flake under parallel test execution

`cudnn_ctc_f32_uniform_t2_c2` intermittently fails when the full
test suite runs in parallel; passes deterministically in isolation.
Likely cuDNN handle contention. **Not a correctness issue** — pure
test infrastructure flake.

### Documentation lifecycle hooks

The `feedback_readme_badges_on_publish` memory entry captures the
"bump README badges on release" gotcha. A pre-commit hook or release
script could automate this rather than relying on memory.

## Audit-surfaced items already closed

Recorded here so future audits don't re-discover them as gaps.

- **`_can_implement` companion fanout** — CLOSED in the alpha.64
  prep cycle. Today: 2727 `_run` ↔ 2733 `_can_implement` in
  `baracuda-kernels-sys`; 4 ↔ 4 in `baracuda-transformer-engine-sys`.
- **`-sys` crate `missing_docs` sweep** — CLOSED (commits `6af9533`
  + `757c9f4`). Zero `missing_docs` warnings workspace-wide;
  workspace lints promoted to `deny`.
- **Tier-2 cross-crate docs/tests polish** — CLOSED (`928d385`).
- **Strided FFI siblings for normalizer + shape ops** — CLOSED in
  Phase 72 (`e4afc03`, will ship alpha.65). 88 new FFI symbols
  across `rms_norm` / `layer_norm` / `softmax` / `log_softmax` (FW +
  BW × 4 dtypes) + `flip` / `roll` / `permute` (FW × 4 dtypes).
- **`bincount` smoke tests** — exist in
  `crates/baracuda-kernels/tests/bincount_smoke.rs` (4 tests).
- **`HyperConnectionPlan` smoke tests** — exist in
  `crates/baracuda-kernels/tests/hyper_connection_smoke.rs` (2 tests).

## How this file gets updated

- New deferral discovered during a phase → add to the matching
  category below with a brief "what's missing + why deferred" line.
- Item ships in a release → remove from this file, add a line to
  the relevant op row in `OP-MATRIX.md`, and append a memory entry
  under `~/.claude/projects/c--Users-cires-OneDrive-Documents-projects-baracuda/memory/`.
- Priority shifts (Fuel asks for something + something gets bumped) →
  reorder within the relevant category.

---

## Phase 15 — quick wins + correctness bugs (complete; shipped alpha.32)

- **MMVQ `w_start_byte_offset` alignment guard** ✓ Phase 15.1. Debug-
  build assertion in `GgufMmvqPlan::select()` gated on
  `#[cfg(debug_assertions)]` (release builds elide the check).
  Per-block-format alignment requirements: 2 bytes for
  Q4_0/Q5_0/Q8_0/Q3_K/Q6_K; 4 bytes for Q4_1/Q5_1/Q2_K/Q4_K/Q5_K/Q8_K.
- **OneHot / Nonzero i64 Rust wrappers** ✓ Phase 15.2. Both
  refactored to take `I: IndexElement = i32` (default preserves
  source-compat). MaskedFill correctly out of scope — it takes a
  `u8` Bool mask, not an index tensor (Phase 11.5's grouping was
  wrong; no `masked_fill_i64idx_*` FFI symbols exist).
- **MoE fixture race fix** ✓ Phase 15.3. The previous `top_k=2`
  test fixture had two experts writing to the same output address
  with no kernel-side synchronization. Rewrote to `top_k=1` with
  `token t → expert t % num_experts`. Reference math was already
  correct; the kernel's no-synchronization contract is now
  surfaced in `OP-MATRIX.md` (MoE row) so callers know.

Items pre-emptively listed here in an earlier ROADMAP revision but
no longer outstanding:

- ~~**CTC backward γ-accumulation bug**~~ — already fixed
  2026-05-16 (see `loss_ctc_backward_smoke.rs` header comment). The
  earlier ROADMAP entry was stale agent-memory inheritance. Hand-
  computed and PyTorch-invariant tests cover f32/f16/bf16/f64.
- ~~**MoE CPU-reference math fix**~~ — turned out to be a fixture
  race, fixed in 15.3 above.

## Phase 16 — pool completion (complete; shipped alpha.33)

- **Bit-exact AdaptiveAvgPool / AdaptiveMaxPool {1,2,3}d** ✓
  Phase 16.1. Replaces cuDNN approximation with bespoke rank-
  agnostic CUDA kernel implementing PyTorch's exact
  `start = floor(i*in/out); end = ceil((i+1)*in/out)`. 16 FFI
  symbols (FW + BW × 4 fp dtypes). MaxPool BW recomputes argmax
  from saved `x` to preserve `*BwArgs` API source-compat. Existing
  callers depending on the approximation will see ±1 input cell
  behavior change on non-divisible cases.
- **LpPool {1,2}d** ✓ Phase 16.2. Bespoke fused kernel —
  `y = (Σ|x|^p)^(1/p)` over the window in one launch. FW + BW × 4
  dtypes. `p == 1` simplifies naturally; `p == ∞` rejected (use
  MaxPool). **Breaking**: descriptor gained `ceil_mode: bool` field.
- **FractionalMaxPool {2,3}d** ✓ Phase 16.3. Bespoke kernel with
  caller-supplied `random_samples: TensorRef<f32, 3>`
  (`[N, C, num_axes]`); no internal RNG state. Window placement
  formula: evenly-spaced base + α perturbation. **Documented
  divergence** from PyTorch's exact `start_index/end_index`
  derivation — bit-exact PyTorch match is a future item if needed.

Carry-forward from Phase 16:

- FractionalMaxPool exact PyTorch formula (current is approximation).
- LpPool 3d (current scope was 1d/2d only).

## Phase 17 — SDPA / attention completion (complete; shipped alpha.34)

- **Flash SDPA sm_89 strided FW sibling** ✓ Phase 17.1. Rewrote the
  hardcoded contiguous addressing (`bh_off * q_len * d_k`) to take
  caller-provided per-dim strides. Touches 5 offset lines + Q-load
  loop + Y-finalize loop + 4 `cp.async` call sites. 2 new FFI
  symbols (f16 + bf16). GQA broadcast works via strides.
  `head_dim` must stay `stride==1` (SMEM tile layout). LSE output
  stays contig (BW routes through sm_80 baseline).
- **SDPA backward + GQA broadcast** ✓ Phase 17.2. Lifted the Phase
  14.4 `Error::Unsupported` rejection. Added `template <bool
  gqa_broadcast>` to `sdpa_dV_strided_kernel` + `sdpa_dK_strided_
  kernel`; host launcher dispatches based on stride detection;
  `if constexpr` routes to `baracuda::atomic::add<T>` (Phase 11.3
  helper) on broadcast. 0 new FFI symbols. Caller MUST pre-zero
  dK/dV under broadcast.

Carry-forward from Phase 17:

- **Flash SDPA sm_89 BW strided** — sm_89 plan remains FW-only
  (BW routes through sm_80 baseline). Future work would add an
  sm_89 Flash BW kernel using `cp.async` + tensor cores.
- **Flash SDPA sm_89 mask support** — sm_89 FW doesn't accept a
  mask at all (in contig or strided form). Separate feature.
- **Paged FlashAttention** — original Phase 6 milestone never
  landed. Separate design effort.

## Phase 18 — sub-byte + quantized completeness (complete; shipped alpha.35)

- **f16 / bf16 activations for `GgufMmvqPlan`** ✓ Phase 18.1. All
  11 block formats × 2 new activation dtypes × contig + strided =
  44 new FFI symbols. Dst dtype matches activation (PyTorch
  convention); f32 accumulator. Type-0/1 formats use templated
  `dequantize_mul_mat_vec<ActT, DstT, BlockT>`; k-quants got
  per-format mechanical rewrites matching the Phase 14.5 actstrided
  pattern. Existing f32-only FFI untouched.

Carry-forward from Phase 18:

- **MMVQ multi-dim activation strides** — Phase 14.5 chose a single
  `stride_y: i64` model (MMVQ is rank-1 at the kernel surface).
  Still no signal from Fuel that multi-dim FFI strides are needed.
  Defer until concrete use case.
- **Mixed-dtype paths** (f16 activation → f32 dst, or vice versa) —
  not implemented; callers can post-cast if they need the alternative.
  Output dtype always matches activation dtype.
Items previously listed here but now shipped:

- ~~**Type-0/1 MMVQ `ncols ≥ 64` debug-build assertion**~~ — shipped
  Phase 22 (alpha.39). The assertion now lives in
  `GgufMmvqBatchedPlan::select()` (NOT `GgufMmvqPlan::select()` —
  single-matrix callers are incidentally safe because OOB lands in
  unallocated zero memory; only the contiguous-batched plan has the
  silent-wrong failure mode). Returns `Error::InvalidProblem` when
  any type-0/1 format is paired with `n_cols < 64`. Release builds
  elide the assertion.

## Phase 27 — Q8_1 MMVQ perf inspection (complete; doc-only, 2026-05-25)

Research / inspection task. Compared Fuel's vendored Q8_1 staging
kernels (`crates/baracuda-kernels-sys/vendor/fuel-q8_1/quantized.cu`,
4537 LOC) against baracuda's existing MMVQ. Findings written to
[`vendor/fuel-q8_1/PHASE_27_ANALYSIS.md`](crates/baracuda-kernels-sys/vendor/fuel-q8_1/PHASE_27_ANALYSIS.md).

**Headline**: at the M=1 workload point that dominates today's
inference decode step, both implementations are gmem-bound and
saturate at the same rate. **No quick-win optimizations** were
portable as constant tweaks.

**The material opportunity** (Tier S1 in the report) is a Phase-sized
refactor: port Fuel's `mul_mat_vec_q<ncols_y>` design + `quantize_q8_1`
staging into baracuda. Targets the **prefill step (M=8) — ~3-7×
speedup** via weight reuse across multiple activation vectors
(Fuel's template parameterizes `ncols_y = 1..8` so a single weight
load amortizes across up to 8 dot products). Not portable as a
small tweak — needs a new MMVQ family (10 qtypes × 8 M-sizes = 80
new launchers) + the Q8_1 staging FFI + host orchestration.

**Recommendation**: schedule a dedicated phase (next non-numeric
slot, "**Multi-M MMVQ via Q8_1 staging**"). Estimated 3-5 days.
The vendored directory **stays** — the future phase re-reads it.

Marginal opportunities (Tier A1-A2 in the report — multi-warp
k-quant blocks, `__dp4a` for Q8_K) were not chosen because they
require benchmarking infrastructure (Phase 29 territory) to gate
whether they're net-positive.

## Phase 24 — Cutlass GEMM re-export FFI facade (complete; shipped alpha.41)

Third and final slice of the Phase 19-surfaced library-backed FFI
facade audit. **Completes the 1.0-freeze prereq**: every
library-backed Rust plan now has a corresponding flat C-ABI
`baracuda-kernels-sys` symbol. cuTENSOR / NPP / CV-CUDA were skipped
per the Phase 23 cuSPARSE precedent — no `baracuda-kernels` plans
wrap them today; their respective parallel safe wrappers
(`baracuda-cutensor`, `baracuda-npp`, `baracuda-cvcuda`) remain the
authoritative API for non-Rust callers needing those libraries.

- **Cutlass GEMM re-export** (210 symbols) — full `cutlass_reexport.rs`
  in `baracuda-kernels-sys/src/`. Exposes the entire
  `baracuda-cutlass-kernels-sys` GEMM surface under the unified
  `baracuda_kernels_gemm_*` namespace so non-Rust callers can drive
  any Cutlass SKU through `baracuda-kernels-sys` directly, without
  taking a separate `baracuda-cutlass-kernels-sys` link-line dep.
  Coverage:
  - 10 non-bias single GEMM (fp16/bf16/tf32/f32_simt/s8/u8 × {rcr, rrr})
  - 2 non-bias DGEMM (f64 × {rcr, rrr})
  - 32 bias-fused fp single GEMM ({Bias, BiasRelu, BiasGelu, BiasSilu}
    × {f16, bf16, tf32, f32_simt} × {rcr, rrr})
  - 16 bias-fused int8 GEMM ({Bias, BiasRelu, BiasGelu, BiasSilu} ×
    {f32bias, i32bias} × {s8, u8} × rcr)
  - 8 bias-fused DGEMM ({Bias, BiasRelu, BiasGelu, BiasSilu} × {rcr, rrr})
  - 2 strided-batched GEMM ({f16, bf16} × rcr)
  - 70 SKU families × 3 entries (`*_run`, `*_workspace_size`,
    `*_can_implement`) = 210 trampolines.
- **`baracuda-kernels-sys` Cargo.toml** gained a normal dep on
  `baracuda-cutlass-kernels-sys` (and forwards `sm80` / `sm90a`
  features through). Different `links` keys
  (`baracuda_cutlass_kernels` vs `baracuda_kernels`) keep the two
  static archives co-existing without Cargo's links-conflict guard
  tripping.
- **Trampoline contract**: pass `(workspace, workspace_bytes)`
  verbatim to the underlying Cutlass symbol. No re-query, no
  validation at the trampoline layer — Cutlass workspace estimates
  are host-pure and don't drift across calls (so the cuSOLVER
  re-query footgun doesn't apply here). All `_run` pointer args are
  device-resident; `_workspace_size` and `_can_implement` are
  host-pure.

Skipped libraries with explicit deferral notes in `lib.rs`:

- **cuTENSOR** — `baracuda-cutensor` exists; `baracuda-kernels`
  has no plan wrapping it.
- **NPP** — `baracuda-npp` exists; no `baracuda-kernels` plan.
- **CV-CUDA** — `baracuda-cvcuda` exists; no `baracuda-kernels` plan.

If `baracuda-kernels` grows plans for any of these in the future,
the matching facade lands then.

## Phase 23 — cuFFT + cuRAND FFI facade (complete; shipped alpha.40)

Second slice of the Phase 19-surfaced library-backed FFI facade audit.
cuFFT and cuRAND both ship with the CUDA toolkit (no feature gate
needed). cuSPARSE was scoped in but skipped — no baracuda-kernels
plans wrap it today; sparse ops live only in the parallel
`baracuda-cusparse` safe wrapper.

- **cuFFT FFI facade** (24 symbols) — 6 plan families wrapped in
  `crates/baracuda-kernels-sys/src/cufft_facade.rs`: `fft_1d`,
  `rfft_1d`, `irfft_1d` × {f32 or c32, f64 or c64}, plus the ND
  variants `fft_nd`, `rfft_nd`, `irfft_nd` (rank 1..=3 via host-
  resident `dims` array). cuFFT manages its own internal scratch via
  the `cufftHandle`, so `*_workspace_size` returns 0 and `*_run`
  ignores `workspace` / `workspace_bytes` (kept in ABI for symmetry
  with the rest of the facade).
- **cuRAND FFI facade** (8 symbols) — 2 plan families in
  `crates/baracuda-kernels-sys/src/curand_facade.rs`: `curand_uniform`
  + `curand_normal` × {f32, f64}. Uniform supports the `(low, high]`
  post-affine remap via the bespoke `affine_inplace` kernel — so the
  facade is gated behind the same `sm80/sm89/sm90a` feature as the
  bespoke side. Each FFI call creates + seeds a transient generator
  (matches the Rust plan's contract).
- **cuSPARSE** — skipped per Phase 22's "qr_batched deferred" precedent:
  the brief listed it in scope but the grep returned zero plans. If
  baracuda-kernels grows cuSPARSE-backed plans in the future, the
  facade lands then.

Patterns retained:

- **Macro-fanout per family** mirroring `cusolver_facade.rs`. Each
  family yields `*_run` + `*_workspace_size` siblings.
- **HOST vs DEVICE residency documented per pointer** in the facade
  module docs (the `dims` array for ND FFT is HOST; everything else
  is DEVICE).
- **No feature gate** for cufft_facade (cuFFT ships with the CUDA
  toolkit). cuRAND facade IS feature-gated, but only because it
  composes the bespoke `affine_inplace` kernel — the cuRAND symbols
  themselves are toolkit-shipped.

## Phase 22 — MMVQ ncols≥64 assertion + cuSOLVER FFI facade (complete; shipped alpha.39)

Closes the first slice of the Phase 19-surfaced "library-backed Rust
plans need flat C-ABI FFI symbols" 1.0-freeze prereq.

- **Type-0/1 MMVQ `ncols >= 64` debug-build assertion** ✓ in
  `GgufMmvqBatchedPlan::select()`. Returns `Error::InvalidProblem`
  for Q4_0/Q4_1/Q5_0/Q5_1/Q8_0 + `n_cols < 64` under
  `#[cfg(debug_assertions)]`. Single-matrix `GgufMmvqPlan` left
  unassertioned with an explanatory comment (the contiguous-batched
  layout is what makes the OOB reads dangerous; single-matrix's OOB
  region is unallocated zero memory and produces the correct answer).
- **cuSOLVER FFI facade** ✓ — 10 cuSOLVER-backed plan families wrapped
  as ~50 flat C symbols in
  `crates/baracuda-kernels-sys/src/cusolver_facade.rs`. Covered:
  Cholesky (non-batched + batched, f32/f64), LU `getrf` (f32/f64; no
  batched in cuSOLVER-Dn), QR `geqrf` + `ormqr` for dense-Q
  materialization (f32/f64), SVD `gesvd` (f32/f64), SVD-batched
  Jacobi `gesvdjBatched` (f32/f64), SVDA-batched strided
  `gesvdaStridedBatched` (f32/f64), eigh `syevd`+`heevd` (f32/f64
  symmetric + Complex32/Complex64 Hermitian), eig 64-bit-index
  `Xgeev` (single entry over `cudaDataType` tag covering all 4
  dtypes), lstsq `_gels` iterative path (f32/f64), solve fused
  `getrf`+`getrs` (f32/f64), inverse over caller-staged identity
  (f32/f64). Macro-fanout pattern matching `pool_cudnn_facade.rs`;
  RAII handle/params/jacobi-info guards. No feature gate (cuSOLVER
  ships with the CUDA toolkit).
- **cuSOLVER bufferSize / handle pairing gotcha** surfaced during
  smoke-test development: cuSOLVER's `_bufferSize` results for some
  ops (notably `Spotrf_bufferSize` and `SSgels_bufferSize`) drift
  across separate transient handles. The agent's initial design
  re-queried bufferSize inside `*_run` against a fresh handle and
  compared to the caller's `workspace_bytes` (which came from a
  transient-handle query in `*_workspace_size`) — this spuriously
  tripped `WS_TOO_SMALL`. Fix: Cholesky / inverse / solve trust the
  caller's `workspace_bytes` directly (cuSOLVER validates internally
  and returns its own status if too small); lstsq re-queries on the
  same handle that runs the op (cuSOLVER's `_gels` is sensitive to
  bufferSize-vs-run handle pairing).
- **cuSOLVER `niters` is a HOST scalar pointer** for `_gels` — not a
  device buffer. The iterative-refinement loop runs on the host; the
  status int is written from the host side. Passing a device pointer
  triggers `STATUS_ACCESS_VIOLATION` on Windows. FFI docstring now
  calls out this residency contract explicitly.

Carry-forward (will be addressed in Phase 23+):

- Remaining library-backed FFI facade coverage: cuFFT, cuRAND,
  cuSPARSE, cuTENSOR, NPP, CV-CUDA, Cutlass re-export surface.
- `mmvq_w_offset_alignment_misaligned_rejected_debug` is a stale
  release-mode test design flaw — the alignment guard is
  `#[cfg(debug_assertions)]` so the test always fails in `--release`.
  Pre-existing; not Phase 22 work.

## Phase 19 — Fuel retirement asks: pool/conv FFI facade + im2col (complete; shipped alpha.36)

Supersedes the original "segment + embedding BW" plan in this slot —
those move to Phase 21+. Phase 19 addresses items 1 + 2 + 3
from Fuel's 2026-05-25 comprehensive retirement ask.

- **Non-adaptive Pool FFI surface** (Item 1) — Avg/MaxPool 1/2/3d
  exist as cuDNN-backed Rust plans (Phase 7 + 11.8) but have NO
  `baracuda-kernels-sys` FFI symbols. Add thin C-ABI wrappers
  exposing `(kernel_size, stride, padding)` params; route through
  the existing cuDNN handle setup.
- **Conv FFI surface** (Item 2) — same gap for Conv1/2/3d +
  ConvTranspose1/2/3d (Phase 11.7) and Upsample (Nearest2d +
  Bilinear2d from `InterpolatePlan`). Add FFI wrappers.
- **NEW im2col / im2col1d / col2im1d** (Item 2) — baracuda has
  none today; bespoke kernels needed. Fuel uses these for the
  conv-via-im2col-and-GEMM fallback lowering + the conv backward
  filter-gradient path.
- **Vendor Fuel's Q8_1 staging kernels for inspection** (Item 3) —
  copy `fuel-cuda-kernels/src/quantized.cu` into
  `crates/baracuda-kernels-sys/vendor/fuel-q8_1/` before Fuel
  deletes it. Not built; inspection-only. Evaluate against
  baracuda's existing MMVQ for shape-specific perf wins.
  Companion task: actually do the comparison; if a Q8_1-staging
  inner-loop or SMEM-tile structure beats the current MMVQ
  implementation at some shape class, port it into the
  corresponding `baracuda_kernels_mmvq_<qtype>_run` kernel.

## Design correction surfaced during Phase 19

The Phase 19 recon revealed a meta-architectural flaw: **only
bespoke kernels in `baracuda-kernels-sys` get the FFI facade
treatment.** Plans backed by NVIDIA libraries (cuDNN, cuBLAS,
cuSOLVER, cuFFT, cuRAND, cuSPARSE, cuTENSOR, NPP, CV-CUDA) only
exist as Rust plans — there's no `baracuda-kernels-sys` FFI symbol
a caller can use directly. This breaks baracuda's "single unified
CUDA-stack facade" premise.

Phase 19 closes the gap for the Fuel-blocking subset (pool +
conv + upsample). **Pre-1.0 freeze task**: audit every other
library-backed Rust plan and add the corresponding
`baracuda-kernels-sys` FFI wrapper. Rough inventory:

- **cuSOLVER-backed**: Cholesky, LU, QR (real + complex, batched +
  non-batched), SVD (real + complex, batched + non-batched), eigh,
  eig, lstsq, solve, inverse, ormqr (real ships; complex pending).
- **cuFFT-backed**: fft 1d/2d/3d, fftshift.
- **cuRAND-backed**: random sampling (uniform, normal, gamma, etc.).
- **cuSPARSE-backed**: sparse ops (limited scope today).
- **cuTENSOR-backed**: einsum-style ops (if any landed).
- **NPP-backed**: image transforms (if any landed beyond what
  shipped via bespoke).
- **CV-CUDA-backed**: image/spatial transforms (if any landed).
- **Cutlass-backed**: GEMM is the big one; `baracuda-cutlass` is
  itself an FFI-shaped crate but the unified `baracuda-kernels-sys`
  re-export surface is missing.

This is mechanical work but substantial in volume (rough estimate:
40-60 new FFI wrappers across the library-backed families). Tracked
as a 1.0-freeze prerequisite — no caller should have to wonder
which crate hosts a given kernel.

## Phase 20 — Fuel retirement asks: MoE (planned, alpha.37)

Item 4 from Fuel's 2026-05-25 ask. Ship **both** Option 1 and
Option 2 together.

- **Option 1: batched MMVQ × N-experts** — new kernel family with
  a single launch processing all (token, expert) pairs via a
  routing triple `(sorted_token_ids, expert_offsets, topk_weights)`.
  Mirror the existing MMVQ matrix: 11 GGUF block formats + FP
  variants for f16/bf16. ~22+ new FFI symbols.
- **Option 2: refresh + expose existing MoE kernels** — baracuda's
  `MoeVariant::{ScalarGguf, Wmma, WmmaGguf}` (Phase 8.5) was
  originally vendored from Fuel's `moe/*.cu` files. Refresh
  against Fuel's current state (in case improvements landed since
  the vendor), and add direct `baracuda-kernels-sys` FFI surface
  so Fuel can call them without going through the Rust plan layer
  (consistent with the Phase 19 FFI facade work).

Once Phase 20 ships, Fuel's `fuel-cuda-kernels` crate retires.

## Phase 25 — segment + embedding BW completion (DONE)

Originally tracked under the Phase 21 slot. Shipped:

- **Segment `Max` / `Min` BW** (sorted + unsorted) — argmax / argmin
  **recomputed in the BW kernel** rather than saved from FW; preserves
  FW API source-compat. Tie-break = first occurrence (PyTorch picks
  last; documented divergence).
- **Segment `Prod` BW** (sorted + unsorted) — direct
  `d_input[k, d] = d_output[seg, d] * (output[seg, d] / input[k, d])`.
  Caller must avoid zero-valued inputs or accept NaN / Inf in the
  gradient.
- **Unsorted Segment `Prod` FW** — atomicMul-via-CAS retry loop on the
  underlying 32 / 64-bit slot. Non-deterministic.
- **`EmbeddingBag` Max mode FW + BW** — FW writes value + per-(b, d)
  contributing-row index (i32); BW scatters dout into dweight at those
  rows via atomicAdd. Tie-break = first occurrence.

Dtype coverage: `f32, f64` for all (BW uses atomicAdd / atomicCAS,
restricted to native-FP-atomic types). EmbeddingBag Max FW also covers
`f16, bf16` (f32 accumulator), index dtypes `i32 + i64`.

New FFI symbols added: 16 segment (8 sorted BW + 8 unsorted BW
plus 2 prod FW) and 10 embedding (8 max FW × dtype/idx plus 2 max BW).

## Phase 22 — linalg completion

- **`BatchedOrmqrWyPlan` complex variants** — real `{f32, f64}` ship
  today; complex needs `cunmqr` rather than `cusolverDnXormqr`.

## Phase 21+ — long-arc roadmap items

These were the original "Phase 11" and "Phase 12" items in the
comprehensive plan before Fuel-driven work pre-empted the numbering.
They remain valid 1.0-freeze gates.

- **sm_90a (Hopper async) specialization** — sibling plans for
  Hopper's WGMMA + async tensor cores + cluster-launch. The
  sibling-plan + arch-dispatcher pattern Phase 10 established for
  sm_89 generalizes here.
- **Blackwell forward-compat** — verify the kernel set compiles +
  runs on sm_100+ once a Blackwell test machine is available.
- **API freeze + 1.0 stability** — review all `pub` surfaces;
  document breaking-change policy; cut `0.1.0-beta.0` once the
  surface settles. Likely involves consolidating the `T: Element`
  vs `T: DeviceRepr + Copy` trait-bound split (currently split by
  whether sub-byte dtypes need to participate; see Phase 13
  pragma).
- **Benchmark suite vs. PyTorch / cuDNN / cuBLAS references** —
  extend the Phase 10 `baracuda-kernels-bench` criterion harness to
  cover the full op matrix with reference comparisons; publish
  perf-vs-baseline tables per release.

---

## Cross-cutting carry-forwards

Not phase-specific; tracked here so they don't fall off the radar.

- **Sparsemax for extents > 1024** — Phase 11.6 lifted the cap from
  64 → 1024 via `cub::BlockRadixSort` + `BlockScan`. Larger rows
  would need a multi-block / global sort pipeline. Low priority
  unless a use case shows up.
- **CTC bespoke flake under parallel test execution** —
  `cudnn_ctc_f32_uniform_t2_c2` intermittently fails when the full
  test suite runs in parallel; passes deterministically in
  isolation. Likely cuDNN handle contention. Not a correctness
  issue — pure test infrastructure flake.
- **Documentation lifecycle hooks** — the
  `feedback_readme_badges_on_publish` memory entry captures the
  "bump README badges on release" gotcha. A pre-commit hook or
  release script could automate this rather than relying on memory.

- **baracuda-cusolver per-function extents (R6 follow-up, 2026-11-16).** Only the LAPACK matrix-argument checks exist (README, "What is checked"). Add `ipiv`/`tau`/`w`/`s`/`info`, the Jacobi, batched, `gels` and multi-GPU extents once NVIDIA's cuSOLVER documentation can be read (docs.nvidia.com was refused by the fetch proxy), each tied to its doc section.

- **baracuda-cusolver: report a nonzero `info` as an error (R6 follow-up, 2026-11-16; PM: not now).** The dense functions return `Ok` when the call is accepted; the factorization status (`info`: singular `U`, non-positive-definite leading minor, non-converged SVD) stays in the caller's device buffer unread. Reporting it needs a stream synchronization and a device-to-host readback on an asynchronous API: a cost and a behaviour change. Design question to settle before building: a separate checked variant (`getrf_checked`, leaves the default async and unchanged) versus checking by default (breaking, every call synchronizes). Not built.

- **Machine-readable instantiation list for the kernels-sys corpus (pm-kernels TASK, 2026-11-23).** One TSV of (kernel symbol, launcher, template args, source file, launch/INSTANTIATE site) generated from the PREPROCESSED .cu: `nvcc -E` per file with the same `-D`/`-I`/`-arch` that `crates/baracuda-kernels-sys/build.rs` gives it (`collect_kernel_files`, build.rs:753, feature-gated blocks included), so macro expansion is real. Consumers: Unpopped's census (it reads corpus text only, so 102 of 535 template kernels show no instantiation; the INSTANTIATE macros are defined in `kernels/include/*.cuh`) and any lift check; dead templates (never instantiated) fall out as the set difference. Prototype: `tools/instantiation-list.py kernels/elementwise` (one directory, `--only SUBSTR`); control `binary_add_f32` -> `launch_binary_pointwise_contig<float, AddFunctor<float>>` at `binary_add_fp.cu:31`. Measured 2026-11-24 at main 012ec162a: `python tools/instantiation-list.py kernels/elementwise` ran over all 220 .cu (nvcc 13.3 -E, sm_89, ~25 min), 1515 `_run` symbols, 0 duplicate symbols, 1503 with a launcher+args; 12 print `-` (affine f16/bf16 x4, prelu and prelu_backward x4 dtypes each: their first template call is not the launcher, a prototype limit). Not run: every other kernels/ directory, feature-gated dirs, vendor launchers. Open: feature gating per file, vendor launchers (flashinfer, mhc: the 102 are mostly vendor header kernels reached from those launchers), deduced-arg launches, where the generated TSV lives and its CI drift check.

- **Move to current Unpopped (CireSnave: dependencies always current; pm-kernels TASK, measured 2026-11-24 at main 8e9e96232, branch `unpopped-bump`).** Workspace pins `unpopped`/`unpopped-vocab`/`unpopped-convert` `~0.47.0`; crates.io has 0.56.5 (`unpopped-cpu-c` 0.56.5, `fishstringer-slang-*` 0.4.3). Bumped all, `cargo check -p <crate>` (DOCS_RS, no CUDA, no forge): `baracuda-cuda-vocab`, `-types`, `-kernels-types`, `-cuda-parse` (also `--tests`), `-kernels-bench` compile with 0 errors. `baracuda-cuda-emit`: 2 errors (E0027, `kernel.rs` Stmt::For lacks `unroll` = a non-semantic hint, ignorable; Stmt::CopyAsync lacks `valid`/`cache`/`l2_prefetch`, ROADMAP U13: `valid` is a zero-fill and must be emitted, not dropped), plus 2 more in `tests/kernel_lowering.rs` (same fields). `baracuda-cuda-seam`: 3 lib errors (E0308 x2 `&Vec<OperandDesc>` vs `&[OperandDesc]`, E0277 `TargetId: From<ArchSku>`) all from ONE cause: published `fireline-synth 0.5.0` depends on `unpopped-vocab 0.47.0`, so two vocab versions coexist; at least 4 more test-only errors at `lib.rs:516,572,667,717` (lib fails first, count not final). Not measured: the forge/CUDA crates, `--tests` for emit past its 2 errors. UPDATE 2026-11-24: `baracuda-cuda-emit` now emits CopyAsync `valid`/`cache`/`l2_prefetch` (text-level pins, no GPU ran; device test of a `valid` 0 lane reading zeros still needs the forge) and names `unroll`; emit and parse test green. Seam remains blocked. Size M: emit CopyAsync `valid`/`cache`/`l2_prefetch` (the real work, S-M) + emit/parse/seam version rule (MAJOR.MINOR follow unpopped: 0.47.x -> 0.56.x, PM allocates); seam blocked until `fireline-synth`/`-grammar` republish on `unpopped-vocab ~0.56` (upstream, route to the fireline owner). PR day 11-25 for types/kernels-types/parse/emit; seam after fireline. Publish order for the PM: baracuda-types, -kernels-types, -cuda-vocab, then -cuda-parse, -cuda-emit, then -cuda-seam.
