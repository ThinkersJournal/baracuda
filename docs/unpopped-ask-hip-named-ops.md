# What the HIP emitter wants from Unpopped (ROADMAP H1, first deliverable)

Answers Unpopped `docs/ir-union-asks.md` section 1c, Mojo 71 and 72.

**Sources.** LLVM `llvmorg-21.1.0` (Apache-2.0 with LLVM exceptions):
`clang/include/clang/Basic/BuiltinsAMDGPU.def` (builtin names, signatures, feature gates) and
`llvm/include/llvm/IR/IntrinsicsAMDGPU.td`; `unpopped` 0.128.1. Only names, signatures and feature
gates were read. **No AMD ISA manual was read**, so nothing below states an instruction's lane
mapping, matrix fragment layout or hazards. Nothing was compiled with `hipcc` or run on AMD.

**Consumer.** None has asked for AMD execution. The order below is by what a later HIP stage needs
first, not by measured demand.

## Named operations (Mojo 72)

| # | operation | builtins (`__builtin_amdgcn_`) | gate | why an opaque `ExternDecl` is not enough |
|---|---|---|---|---|
| 1 | lane index and wave size | `mbcnt_lo`, `mbcnt_hi` | none | Every warp-level statement depends on it, and an AMD wave is 32 or 64 lanes. We need the IR's subgroup lane id and size to stay the only spelling, so no new name: listed so the dependency is visible. |
| 2 | cross-lane reads and permutes | `readfirstlane`, `readlane`; `permlane16`, `permlanex16` (gfx10); `permlane64` (gfx11); `permlane16_var`, `permlanex16_var` (gfx12); `permlane16_swap`, `permlane32_swap` | per column | They are convergent. `Effects::sync` can say so, but the checker and oracle then know nothing about which lane is read. We want them as `CollectiveKind` forms. The existing `ShuffleMode` (`Idx`, `Up`, `Down`, `Xor`) may already cover `readlane`; the permute-within-16 forms take per-lane selector words and do not fit it. |
| 3 | transposed shared-memory reads | `ds_read_tr4_b64_v2i32`, `ds_read_tr6_b96_v3i32`, `ds_read_tr8_b64_v2i32`, `ds_read_tr16_b64_v4{i16,f16,bf16}` | `gfx950-insts` | It can be declared today (an `ExternDecl` with a read `MemOperand` on `Shared` and packed results), which is enough to emit. A named statement is wanted only if the oracle should compute it, which needs the ISA manual's lane mapping. Lower priority than 2. |
| 4 | buffer resources | `make_buffer_rsrc` (base pointer, 16-bit stride, 32-bit record count, 32-bit flags), and the buffer load/store intrinsics that take the result | none | The result is an opaque 128-bit descriptor. An `ExternDecl`'s parameters and results are `ElementKind`s, so a descriptor cannot be passed between two calls. This needs an IR value type or a descriptor operand. |
| 5 | packed conversions and 3-input logic | `cvt_pk_fp8_f32`, `cvt_pk_bf8_f32`, `cvt_pk_f32_fp8` (`fp8-conversion-insts`), `perm` (gfx8), `bitop3_b32`/`_b16` (`bitop3-insts`) | per name | Pure and per lane, so `ExternDecl` with `Effects { pure: true }` is enough. **No ask.** |

## `MmaAtom` constructors (Mojo 71)

`MmaAtom::new` is public and checks that each layout is a bijection, so the constructors need only
the shapes and the fragment layouts. Builtin names give `(M, N, K)` and the element types:

- **Matrix core (`mai-insts`, then `gfx950-insts`):** `mfma_f32_{32x32x8,16x16x16}f16`,
  `mfma_f32_{32x32x8,16x16x16}bf16_1k`, `mfma_i32_{32x32x8,16x16x16}i8`,
  `mfma_f64_{16x16x4,4x4x4}f64`, `mfma_f32_{16x16x32,32x32x16}_{f16,bf16}`,
  `mfma_f32_{16x16x32,32x32x16}_{fp8,bf8}_{fp8,bf8}`.
- **Wave matrix (`gfx11-insts`):** `wmma_{f32,f16,bf16,i32}_16x16x16_*`, in separate `_w32` and
  `_w64` forms. The wave size changes the fragment type, so each is its own atom (`lanes` differs).

**Blocker:** the thread-value layouts come from AMD's ISA manuals, which have not been read here.
Ask Unpopped not to add a constructor from the shapes above alone.

## Memory hints

Not read. No ask until a HIP stage lowers a load or store with a cache hint and the AMD modifiers have
been checked against the manual.

## Targets

`unpopped-vocab` 0.128.1 already parses `rocm:` tokens (`rocm:gfx90a`, `rocm:gfx942`,
`rocm:gfx1100` appear in its tests). We need capability entries for whichever of `gfx942`, `gfx950`,
`gfx11xx` and `gfx12xx` gain an atom or operation above.
