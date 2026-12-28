// SPDX-License-Identifier: MIT OR Apache-2.0
//! Kernel-layer lowering for the CUDA backend (ROADMAP row U20), **stages 2 and 3: the memory and control subset, then the four statements of board 434 C**.
//!
//! [`Cuda::lower_kernel`](crate::Cuda) lowers a [`KernelFn`] to one `extern "C" __global__` function. It runs
//! [`check_kernel`] itself (the input is data; the checker is the only gate) and then either spells the kernel
//! **exactly** or declines it **by name**, as `LowerError::UnsupportedKernel`. Nothing is approximated.
//!
//! # The argument block (ABI "B", PM ruling 2026-11-14)
//!
//! A buffer is addressed by logical coordinates *through its view* (shape, strides, base offset), so a launcher
//! has to pass those. The emitted function takes the buffer **pointers** first, in parameter order, then **one
//! by-value struct** `a` holding everything else:
//!
//! ```text
//! extern "C" __global__ void __launch_bounds__(256) baracuda_cuda_kernel_k(const float* p0, int* p1, Args_k a)
//! struct Args_k { long long b0_shape[R0]; long long b0_stride[R0]; long long b0_base; ...; unsigned int s2; };
//! ```
//!
//! Per buffer parameter `i` of rank `R`: `b<i>_shape` and `b<i>_stride` (`R` signed 64-bit element counts and
//! element strides) and `b<i>_base` (element offset added before address math). Per scalar parameter `i`:
//! `s<i>`. The struct is an **ordinary by-value kernel parameter**, so it works on every `sm` (Pascal included);
//! `__grid_constant__` (sm_70+) is deliberately not used. The exact layout (field order, offsets, size,
//! alignment) is attached as [`KernelInterface::params_block`], one field per array element (`b0_shape0`,
//! `b0_stride0`, ..., `b0_base`, `s2`), so a launcher builds the bytes from the interface, and the source
//! carries a `static_assert` on the size and the alignment (NVRTC has no constant `offsetof`: the offsets are C's natural sequential layout of the declared members, and the size and alignment check catches a wrong member size or count).
//!
//! The pointers plus the block must fit the classic 4 KB kernel-parameter limit and every buffer's rank must be
//! declared and at most [`MAX_RANK`]; otherwise the kernel is declined by name.
//!
//! # Pointer locals (ROADMAP U9c)
//!
//! A pointer local is a native C pointer (`T*`, `const T*` if it can name a `Read` buffer) in the space its declaration writes
//! (`Global`, `Shared` or `Private`). `SetPtr` (`Base`, `Offset`, `Select`, `Element`, `FromInt`) assigns an address expression and
//! `Place::Ptr` is an indexed access through it. A pointer array is the kernel's own per-thread `T* l[N]` (`StorePtr` writes an
//! element, the index trapping when out of range) and `PtrToInt` is the real address as a `U64` that only `FromInt` takes back
//! (arithmetic on a `U64` is not lowered, so a byte offset is refused by name). No tag, base id or bounds exists in the output, and a
//! space is never inferred or tested at run time: a `Generic` space and `FromArray` (a host pointer array) are refused by name.
//!
//! # Raw places and the word compare-and-swap (ROADMAP U115)
//!
//! `Place::Raw` is a checked, byte-addressed element of a buffer (byte 0 is the view origin, strides are ignored; a misaligned or
//! out-of-range byte offset traps). `AtomicCas` on a raw `U32` is CUDA's `atomicCAS` at that address (relaxed, device wide); a stronger
//! order, a cluster scope and any other element are refused by name. The byte offset is the IR's own expression: the emitter never
//! masks, re-bases or rebuilds an address, and no pointer is turned into an integer for it.
//!
//! # What stage 2 lowers
//!
//! `Let`, `Load`, `Assign`, `Store`, `If`, `For`, `While`, `Break`, `Continue`, `Return` and a `Block`-scope
//! `Barrier`; a launch shape (`blockIdx`/`threadIdx`/`blockDim`/`gridDim` for `Exec`, `__launch_bounds__`, and `__cluster_dims__` for a cluster launch),
//! static `Shared` allocations (`__shared__`), and the expressions `Const`, `ConstInt`, `Local`, `Exec`,
//! `Add`/`Sub`/`Mul` (wrapping on integers), float `Div`, the float `Neg`/`Abs`/`Sqrt`/`Floor`/`Ceil`/`Trunc`/`Round`, the six comparisons and `Cast`. Types: `F32`, `F64`,
//! `I32`, `U32` and `I64` for locals and every value; buffers may have any element type of the CUDA type table
//! but only the five above are loaded or stored. An out-of-bounds coordinate or `Shared` index, or a zero `For`
//! step, executes `__trap()`, as the IR's semantics trap.
//!
//! # `mbarrier` (ROADMAP S12a-2)
//!
//! `MbarInit`, `MbarArrive` (no transaction count) and `MbarWait` lower to the plain sm_80 spellings of `mbarrier.init`,
//! `mbarrier.arrive` and a `mbarrier.test_wait.parity` loop on a `Shared` allocation of 64-bit elements (`U64`, as the published fixtures declare it, or `I64`); `#error` guard
//! below sm_80. `MbarCompleteTx` is refused by name.
//!
//! # Tensor-map copies (ROADMAP S4; runtime unverified, ptxas for `sm_90a` only)
//!
//! `CopyTensor` (the tile load) lowers to `cp.async.bulk.tensor.{1d..5d}.shared::cluster.global.mbarrier::complete_tx::bytes`,
//! with the address of the host-built `CUtensorMap` in a global buffer; `MbarArrive` with a transaction count lowers to
//! `mbarrier.arrive.expect_tx`. NVIDIA only (board 619 A). `CopyTensorStore` lowers to the `.bulk_group` forms of
//! `cp.async.bulk.tensor` and `cp.reduce.async.bulk.tensor`, with `BulkCommit` and `BulkWait` as `commit_group` and
//! `wait_group`; a float `Min` or `Max` reduction is refused. `PrefetchTensor` lowers to
//! `cp.async.bulk.prefetch.tensor.{1d..5d}.L2.global`, which completes on nothing. `GatherTensor` and `ScatterTensor` lower to the
//! `.tile::gather4` load (`shared::cta`; `sm_100` or newer) and `.tile::scatter4` store (`sm_100a`), trapping on a negative
//! column or row. `TensorMapReplace` lowers to `tensormap.replace.tile.*`, `TensorMapFence` to
//! `fence.proxy.tensormap::generic`, and `TensorMapCopyFence` to `tensormap.cp_fenceproxy`. The im2col mode and cache
//! policies are refused by name.
//!
//! # Tensor memory (ROADMAP S12a-1; runtime unverified, ptxas for `sm_100a` only)
//!
//! A `Tensor` allocation is the 32-bit tensor-memory address that `tcgen05.alloc` writes, kept in one `__shared__` word (it is not an
//! array: an ordinary access is refused). `Tcgen05Alloc`, `Tcgen05RelinquishPermit` and `Tcgen05Dealloc` lower to the `.cta_group::1`
//! forms with `.sync.aligned` (a whole warp issues them, which the kernel arranges); the source carries an `#error` guard for an
//! older `__CUDA_ARCH__` and the interface requires `sm_100a` or newer. A `Private` allocation is a per-thread register array (`pv<i>`), a
//! subgroup launch is lowered when its range contains 32 (the warp) on whole warps, and `Tcgen05Ld` (32x32b, a power of two of columns up to
//! 128) lowers to `tcgen05.ld.sync.aligned.32x32b.x<N>.b32` followed by `tcgen05.wait::ld` (S12a-4). `Tcgen05Commit` (one barrier, no multicast, no mask) lowers to
//! `tcgen05.commit.cta_group::1.mbarrier::arrive::one`; `Tcgen05Mma` lowers to `tcgen05.mma.cta_group::1.kind::f16` for K-major unswizzled `Canonical` operands of `F16`/`Bf16`, an `F32` accumulator and `m = 128` (S12a-5; `A` may also come from tensor memory (`[a-tmem]`) and the `.collector::a::{fill,use,lastuse}` suffix prints; the rest is refused by name), and the forms ROADMAP S12 holds (a commit multicast with a `ctaMask`, an `mbarrier` arrive with a count or a
//! mask, an `expect_tx` multicast) are not built.
//!
//! # `Wgmma` (ROADMAP S3; runtime unverified, ptxas for `sm_90a` only)
//!
//! `WgmmaFence`, `Wgmma`, `WgmmaCommit` and `WgmmaWait` lower to `wgmma.fence`, `wgmma.mma_async.m64nNk16`,
//! `wgmma.commit_group` and `wgmma.wait_group` for `F16` / `Bf16` operands from `Shared` in an unswizzled `Canonical`
//! layout (K-major or MN-major) and an `F32` accumulator. The 64-bit matrix descriptors are derived from the allocation's
//! address and the layout's offsets (PTX ISA 9.5 9.7.17.5.1.2.2). `A` from registers, a swizzle, other types and
//! `.satfinite` are refused by name. The source carries an `#error` guard for any target but `sm_90a`.
//!
//! # `Mma`
//!
//! A dense `mma.sync.aligned` atom with an `F32` accumulator lowers: `m16n8k16` and `m16n8k8` with `F16` or `Bf16`
//! inputs, `m16n8k8` and `m16n8k4` with tf32 inputs, each as its shipped [`unpopped::mma::MmaAtom`] constructor builds
//! it. The 2:4 sparse `m16n8k16` atoms (`F16`, `Bf16`) lower to `mma.sp::ordered_metadata`, with the layouts stated
//! in `mma_sync`; that needs a toolchain with PTX ISA 8.5. The fragments are `Private` arrays (a 16-bit float one may
//! be declared and accessed), and the source needs sm_80 or newer. Every other atom is declined by name.
//!
//! # Stage 3: the four statements ruled by board 434 C (NVIDIA only)
//!
//! `CopyAsync`, `AsyncCommit` and `AsyncWait` lower to `cp.async.ca.shared.global`, `cp.async.commit_group` and
//! `cp.async.wait_group N` (a `Shared` destination, a global source, 4, 8 or 16 bytes). They need **sm_80 or newer**:
//! the source carries an `#error` guard for an older `__CUDA_ARCH__` and the interface lists the requirement in
//! [`KernelInterface::requires`], so a consumer on Pascal declines before it compiles. Conditions the hardware needs that
//! the IR does not promise (the whole run in bounds, a unit innermost source stride, natural alignment of both addresses)
//! are checked and trap. `Collective` lowers at `Subgroup` scope only, as a warp of 32 with the full mask: `Shuffle`
//! (`Idx` any integer, `Up`/`Down`/`Xor` with a `u32` distance or mask, since a signed one means something else off the
//! ends of the warp), `Vote`, `Broadcast`, `Reduce` and `Scan` (inclusive and exclusive) with `Sum` (wrapping on an integer),
//! `Max`, `Min` (NaN-propagating on a float, lane 0 of an exclusive scan `-inf` / `+inf`), `Prod` (wrapping on a signed integer,
//! identity 1), `And`, `Or` and `Xor`; `Sum` and `Prod` on floats fold in a different order from the oracle's left-to-right fold, so
//! compare within a tolerance unless the data make every partial result exact. A `Block`-scope collective, a block that is
//! not whole warps, `CollectiveTuple`, `ReduceWith` and `ScanWith` decline by name. A 16-bit float (`F16`, `Bf16`) is MOVED: buffer load and store, and locals; its arithmetic, comparisons, casts, scalar parameters and arrays decline by name. A collective on one lowers (`Shuffle`, `Broadcast`, `Reduce`, `Scan` with `Sum`, `Prod`, `Max`, `Min`; each fold step rounds to the value type; the checker refuses a vote). The emitted source says it lowers these
//! statements for NVIDIA only (board 434 C). Targets other than NVIDIA decline them by name in their own emitters; this crate
//! has only the NVIDIA one.
//!
//! # `LaunchGrid` (ROADMAP U49, board 539): CUDA dynamic parallelism, NVIDIA only
//!
//! A `LaunchGrid` names a function of a [`Module`], so it is lowered by [`Cuda::lower_launch_module`](crate::Cuda::lower_launch_module),
//! which emits the entry kernel and every kernel launched from it (one `__global__` per launched function and block shape). The child's
//! argument block is built on the launching thread from the parent's own (a buffer keeps its shape, strides and base). A grid extent of
//! zero, or a launch the device runtime rejects, executes `__trap()`. There is no wait statement. The source needs relocatable device
//! code linked with `cudadevrt` (CUDA 12 or newer), which the interface states. NVIDIA CUDA targets only: emitters for other targets must decline it
//! by name. A launched function with a `max_depth` is declined by name.
//!
//! Everything else is declined by name: any other statement (named by its variant, so a new `Stmt` variant is
//! named too), any other expression node, a `Subgroup`, `Cluster` or `Device` barrier, a multi-device
//! launch, a cluster launch with a fallback shape, a dynamic allocation other than one `Shared` array per kernel (never in a launched function), a result local, a packed local, `ClusterPeer`,
//! `Peer` and `Multicast` places.

use unpopped::backend::{GeneratedKernel, LowerError, Spelling};
use unpopped::exec::{ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{BinaryOp, ReduceOp, ScalarExpr, UnaryOp};
use unpopped::kernel::{
    AtomicOp, BarrierKind, Block, BufferRole, CacheHint, CallArg, CollectiveKind, KernelFn,
    LaunchStream, Major, MemoryOrder, Module, OperandLayout, ParamKind, Place, PtrBase, PtrExpr,
    ShuffleMode, Stmt, SurfaceBoundary, Swizzle, Tcgen05ATmem, Tcgen05CollectorOp, TensorMapField,
    VoteKind, check_kernel, check_module,
};
use unpopped::kernel_interface::{KernelInterface, LaunchBounds, ParamsBlock, ParamsBlockField};
use unpopped::types::{Ty, infer_ty_in};
use unpopped_vocab::ElementKind;

use crate::typed::{self, type_name};

/// The largest buffer rank the argument block carries (an over-rank kernel is declined by name).
pub(crate) const MAX_RANK: u8 = 4;

/// The classic CUDA kernel-parameter limit in bytes (pointers plus the by-value argument block).
const MAX_PARAM_BYTES: u32 = 4096;

fn refuse(detail: impl Into<String>) -> LowerError {
    LowerError::UnsupportedKernel {
        detail: detail.into(),
    }
}

/// The leading identifier of a `Debug` form (`Let`, `AsyncWait`, `Cast`, ...), so a variant added to `Stmt` or
/// `ScalarExpr` later is still named in the decline instead of falling into a wildcard.
fn variant_name(debug: &str) -> String {
    debug
        .split(|c: char| !(c.is_alphanumeric() || c == '_'))
        .next()
        .unwrap_or_default()
        .to_string()
}

/// The variant name of a statement (`Let`, `AsyncWait`, ...).
pub(crate) fn stmt_name(s: &Stmt) -> String {
    variant_name(&format!("{s:?}"))
}

/// `x` as a C identifier fragment.
fn ident(x: &str) -> String {
    let s: String = x
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    if s.is_empty() { "_".into() } else { s }
}

/// The five types stage 2 computes in.
fn computed(t: ElementKind) -> bool {
    matches!(
        t,
        ElementKind::F32
            | ElementKind::F64
            | ElementKind::I32
            | ElementKind::U32
            | ElementKind::I64
    )
}

/// The CUDA type of a 16-bit float value. A half value is MOVED (buffer load and store, local); arithmetic, comparisons and
/// casts on it are declined: the IR rounds those once per statement, `__half` operators once per operation. (A collective's fold step is one such
/// rounding, and is lowered.)
fn half_ctype(t: ElementKind) -> Option<&'static str> {
    match t {
        ElementKind::F16 => Some("__half"),
        ElementKind::Bf16 => Some("__nv_bfloat16"),
        _ => None,
    }
}

/// The register form of an element `ld/st.shared::cluster` is printed for: bit width, C type, inline-asm constraint.
struct ClusterWord {
    bits: u32,
    ctype: &'static str,
    constraint: char,
}

fn cluster_word(elem: ElementKind) -> Option<ClusterWord> {
    let (bits, ctype, constraint) = match elem {
        ElementKind::F32 => (32, "float", 'f'),
        ElementKind::F64 => (64, "double", 'd'),
        ElementKind::I32 => (32, "int", 'r'),
        ElementKind::U32 => (32, "unsigned int", 'r'),
        ElementKind::I64 => (64, "long long", 'l'),
        ElementKind::U64 => (64, "unsigned long long", 'l'),
        _ => return None,
    };
    Some(ClusterWord {
        bits,
        ctype,
        constraint,
    })
}

/// A packed 4-bit integer element (`U4`, `I4`). It is only read from a buffer and widened to `I32` exactly (the low nibble of byte
/// `i / 2` holds element `i` for even `i`, the high nibble for odd `i`); every other use of one is declined by name.
fn is_nibble(t: ElementKind) -> bool {
    matches!(t, ElementKind::U4 | ElementKind::I4)
}

/// The C type of a value the kernel layer holds: the typed table, plus the 16-bit floats.
fn value_ctype(t: ElementKind) -> Option<String> {
    type_name(t).or_else(|| half_ctype(t).map(str::to_string))
}

/// The headers the emitted `texts` need for their 16-bit float types.
fn half_includes(texts: &[&str]) -> &'static str {
    let has = |n: &str| texts.iter().any(|t| t.contains(n));
    match (has("__half"), has("__nv_bfloat16")) {
        (false, false) => "",
        (true, false) => {
            "#include <cuda_fp16.h>
"
        }
        (false, true) => {
            "#include <cuda_bf16.h>
"
        }
        (true, true) => {
            "#include <cuda_fp16.h>
#include <cuda_bf16.h>
"
        }
    }
}

/// A type a local or an expression may have.
fn held(t: ElementKind) -> bool {
    computed(t) || half_ctype(t).is_some()
}

fn is_float(t: ElementKind) -> bool {
    matches!(t, ElementKind::F32 | ElementKind::F64)
}

fn is_signed_int(t: ElementKind) -> bool {
    matches!(t, ElementKind::I32 | ElementKind::I64)
}

/// The least (`greatest == false`) or greatest value of an integer type, as a C expression of type `tn`; `None` for a type that is not an
/// integer of the CUDA table. The identity an exclusive integer `Max` / `Min` scan hands lane 0.
fn int_extreme(t: ElementKind, greatest: bool, tn: &str) -> Option<String> {
    let lit = match (t, greatest) {
        (ElementKind::I8, false) => "-128",
        (ElementKind::I8, true) => "127",
        (ElementKind::I16, false) => "-32768",
        (ElementKind::I16, true) => "32767",
        (ElementKind::I32, false) => "(-2147483647 - 1)",
        (ElementKind::I32, true) => "2147483647",
        (ElementKind::I64, false) => "(-9223372036854775807ll - 1)",
        (ElementKind::I64, true) => "9223372036854775807ll",
        (ElementKind::U8 | ElementKind::U16 | ElementKind::U32 | ElementKind::U64, false) => "0",
        (ElementKind::U8, true) => "255",
        (ElementKind::U16, true) => "65535",
        (ElementKind::U32, true) => "4294967295u",
        (ElementKind::U64, true) => "18446744073709551615ull",
        _ => return None,
    };
    Some(format!("(({tn}){lit})"))
}

/// The unsigned C type of the same width, for wrapping signed arithmetic.
fn unsigned_of(t: ElementKind) -> &'static str {
    match t {
        ElementKind::I64 => "unsigned long long",
        _ => "unsigned int",
    }
}

/// Size and alignment in bytes of a field of `t` in the argument block (the C types of [`type_name`]).
fn size_align(t: ElementKind) -> Option<u32> {
    Some(match t {
        ElementKind::F32 | ElementKind::F32Strict | ElementKind::I32 | ElementKind::U32 => 4,
        ElementKind::F64 | ElementKind::I64 => 8,
        ElementKind::I8 | ElementKind::U8 => 1,
        ElementKind::I16 | ElementKind::U16 => 2,
        _ => return None,
    })
}

/// One member of the argument block, in declaration order.
struct Field {
    /// C declaration text, e.g. `long long b0_shape[2];`.
    decl: String,
    /// Interface fields this member stands for: `(name, element type, byte offset)`.
    parts: Vec<(String, ElementKind, u32)>,
}

/// The laid-out argument block.
struct ArgBlock {
    fields: Vec<Field>,
    size: u32,
    align: u32,
}

fn round_up(x: u32, a: u32) -> u32 {
    x.div_ceil(a) * a
}

/// Lay the block out in C's natural order: sequential members, each at the next multiple of its alignment.
fn layout(k: &KernelFn) -> Result<ArgBlock, LowerError> {
    let mut fields = Vec::new();
    let mut at = 0u32;
    let mut align = 1u32;
    let place = |at: &mut u32, align: &mut u32, a: u32, bytes: u32| -> u32 {
        *at = round_up(*at, a);
        let o = *at;
        *at += bytes;
        *align = (*align).max(a);
        o
    };
    for (i, p) in k.params.iter().enumerate() {
        match &p.kind {
            ParamKind::Buffer { rank, .. } => {
                let r = match rank {
                    Some(r) if (1..=MAX_RANK).contains(r) => u32::from(*r),
                    Some(r) => {
                        return Err(refuse(format!(
                            "kernel `{}`: buffer `{}` has rank {r}, above the argument block's bound of {MAX_RANK}",
                            k.name, p.name
                        )));
                    }
                    None => {
                        return Err(refuse(format!(
                            "kernel `{}`: buffer `{}` has no declared rank, which the argument block's shape and stride arrays need",
                            k.name, p.name
                        )));
                    }
                };
                for arr in ["shape", "stride"] {
                    let o = place(&mut at, &mut align, 8, 8 * r);
                    fields.push(Field {
                        decl: format!("long long b{i}_{arr}[{r}];"),
                        parts: (0..r)
                            .map(|d| (format!("b{i}_{arr}{d}"), ElementKind::I64, o + 8 * d))
                            .collect(),
                    });
                }
                let o = place(&mut at, &mut align, 8, 8);
                fields.push(Field {
                    decl: format!("long long b{i}_base;"),
                    parts: vec![(format!("b{i}_base"), ElementKind::I64, o)],
                });
            }
            ParamKind::Scalar { ty, .. } => {
                let (t, a) = type_name(*ty).zip(size_align(*ty)).ok_or_else(|| {
                    refuse(format!(
                        "kernel `{}`: scalar `{}` of type {ty:?} has no CUDA spelling",
                        k.name, p.name
                    ))
                })?;
                let o = place(&mut at, &mut align, a, a);
                fields.push(Field {
                    decl: format!("{t} s{i};"),
                    parts: vec![(format!("s{i}"), *ty, o)],
                });
            }
            // ROADMAP U23: a group of scalar arguments. The launcher's argument block is one flat C struct, so each field is a
            // member of its own (`p<i>_f<j>`) at the next offset aligned to its size (the natural C layout `ParamsBlock::of_struct`
            // describes), and the field's local reads that member exactly as a scalar parameter's does.
            ParamKind::Struct { fields: sf } => {
                for (j, f) in sf.iter().enumerate() {
                    let (t, a) = type_name(f.ty).zip(size_align(f.ty)).ok_or_else(|| {
                        refuse(format!(
                            "kernel `{}`: field `{}` of struct `{}` of type {:?} has no CUDA spelling",
                            k.name, f.name, p.name, f.ty
                        ))
                    })?;
                    let o = place(&mut at, &mut align, a, a);
                    fields.push(Field {
                        decl: format!("{t} p{i}_f{j};"),
                        parts: vec![(format!("p{i}_f{j}"), f.ty, o)],
                    });
                }
            }
            // A pointer parameter of a called function is a native `T*` function parameter, outside the argument block.
            ParamKind::Pointer { .. } => {}
            _ => {
                return Err(refuse(format!(
                    "kernel `{}`: parameter `{}` is a kind this backend has not been taught",
                    k.name, p.name
                )));
            }
        }
    }
    if fields.is_empty() {
        // An empty C struct has size 1 in CUDA C++; make that explicit so the layout is not a guess.
        fields.push(Field {
            decl: "unsigned char _unused;".into(),
            parts: vec![("_unused".into(), ElementKind::U8, 0)],
        });
        at = 1;
    }
    let size = round_up(at, align);
    Ok(ArgBlock {
        fields,
        size,
        align,
    })
}

/// The expression and statement lowerer for one kernel.
struct Cx<'a> {
    k: &'a KernelFn,
    tys: Vec<Ty>,
    /// `Some(member)` for a local bound to a scalar parameter.
    scalar_local: Vec<Option<String>>,
    out: String,
    depth: usize,
    fresh: u32,
    /// The kernel uses `cp.async` (needs sm_80 or newer).
    async_used: bool,
    /// The kernel uses a `tcgen05` statement (needs sm_100a; ROADMAP S12a).
    tcgen05_used: bool,
    /// The kernel maps a pointer into another block's `Shared` memory with `mapa` (needs sm_90).
    mapa_used: bool,
    /// The kernel loads or stores with `.shared::cluster` (needs sm_90).
    cluster_shared_used: bool,
    /// The kernel uses a `wgmma` statement (needs sm_90a; ROADMAP S3).
    wgmma_used: bool,
    /// The `D` fragments of the kernel's `Wgmma` statements: (allocation, elements).
    wgmma_d: Vec<(u32, u64)>,
    /// The kernel uses an `mbarrier` statement (needs sm_80 or newer; ROADMAP S12a-2).
    mbar_used: bool,
    /// The kernel uses an `mma.sync` statement (needs sm_80 or newer).
    mma_used: bool,
    /// The kernel uses a tensor-map copy or an `mbarrier` arrive with a transaction count (needs sm_90 or newer; ROADMAP S4).
    bulk_used: bool,
    /// The kernel uses `GatherTensor` (needs sm_100 or newer; ROADMAP S4).
    gather_used: bool,
    /// The kernel uses `ScatterTensor` (needs sm_100a; ROADMAP S4).
    scatter_used: bool,
    /// The kernel replaces a tensor map's swizzle atomicity (needs sm_100 or newer; ROADMAP S4).
    atomicity_used: bool,
    /// The `Shared` allocations a tensor-map copy reads or writes: declared 128-byte aligned.
    tile_allocs: Vec<u32>,
    /// The kernel lowers a statement restricted to NVIDIA targets (board 434 C).
    flagged: bool,
    /// The kernels a `LaunchGrid` may start: empty outside [`lower_launch_module`].
    children: &'a [Child],
    /// The functions this one may call (`Stmt::Call`), each emitted once as a `__device__` function.
    devs: &'a [Dev],
    /// Lowering a `__device__` function, not a `__global__` kernel.
    device_fn: bool,
    /// The kernel launches a grid (needs the device runtime).
    launch_used: bool,
    /// Per local: it is a pointer that names read-only memory, so its C type is `const T*`.
    ptr_const: Vec<bool>,
}

/// A function called with `Stmt::Call`: emitted once as a plain `__device__` function, called plainly at each site.
struct Dev {
    callee: u32,
    name: String,
    sname: String,
    kernel: KernelFn,
}

/// One launched function under one block shape, as the launching kernel names it.
struct Child {
    callee: u32,
    block: [u32; 3],
    name: String,
    sname: String,
    kernel: KernelFn,
}

impl Cx<'_> {
    fn line(&mut self, text: &str) {
        for _ in 0..self.depth {
            self.out.push_str("    ");
        }
        self.out.push_str(text);
        self.out.push('\n');
    }

    fn tmp(&mut self, what: &str) -> String {
        self.fresh += 1;
        format!("_{what}{}", self.fresh)
    }

    fn scalar_ty(&self, e: &ScalarExpr) -> Result<ElementKind, LowerError> {
        let ty = infer_ty_in(e, self.k.compute, &self.tys).map_err(|er| {
            refuse(format!(
                "kernel `{}`: ill-typed expression: {er:?}",
                self.k.name
            ))
        })?;
        match ty {
            Ty::Scalar(t) if held(t) => Ok(t),
            Ty::Scalar(t) => Err(refuse(format!(
                "kernel `{}`: a value of type {t:?} is not lowered yet (stage 2 computes in f32, f64, i32, u32 and i64)",
                self.k.name
            ))),
            other => Err(refuse(format!(
                "kernel `{}`: a packed value ({other:?}) is not lowered yet",
                self.k.name
            ))),
        }
    }

    fn local_name(&self, i: u32) -> String {
        match &self.scalar_local[i as usize] {
            Some(m) => format!("a.{m}"),
            None => format!("l{i}"),
        }
    }

    fn local_ctype(&self, i: u32) -> Result<String, LowerError> {
        let d = self.k.locals[i as usize];
        if d.lanes != 1 || !held(d.elem) {
            return Err(refuse(format!(
                "kernel `{}`: local {i} ({:?}, {} lane(s)) is not lowered yet (stage 2 computes in f32, f64, i32, u32 and i64)",
                self.k.name, d.elem, d.lanes
            )));
        }
        value_ctype(d.elem).ok_or_else(|| {
            refuse(format!(
                "kernel `{}`: no CUDA spelling for local {i}",
                self.k.name
            ))
        })
    }

    /// Spell `e` exactly, or decline it by node name.
    fn ex(&self, e: &ScalarExpr) -> Result<String, LowerError> {
        let t = self.scalar_ty(e)?;
        let spelled = |s: Result<Spelling, LowerError>| -> Result<String, LowerError> {
            s?.spelled().map_err(LowerError::from)
        };
        // The exact widening of a packed 4-bit local to `I32`: the local already holds the widened value.
        if let ScalarExpr::Cast(inner, spec) = e
            && let ScalarExpr::Local(i) = &**inner
            && spec.to == ElementKind::I32
            && self.k.locals[*i as usize].lanes == 1
            && is_nibble(self.k.locals[*i as usize].elem)
        {
            return Ok(self.local_name(*i));
        }
        if half_ctype(t).is_some() && !matches!(e, ScalarExpr::Local(_)) {
            if let Some(text) = self.half_op(e) {
                return Ok(text);
            }
            return Err(refuse(format!(
                "kernel `{}`: expression node `{}` of type {t:?} is not lowered (a 16-bit float value is moved, not computed)",
                self.k.name,
                variant_name(&format!("{e:?}"))
            )));
        }
        Ok(match e {
            ScalarExpr::Const(v) => match self.k.compute {
                ElementKind::F32 => spelled(typed::const_f32(*v))?,
                ElementKind::F64 => spelled(typed::const_default(*v))?,
                c => {
                    return Err(refuse(format!(
                        "kernel `{}`: an untyped `Const` at compute type {c:?} is not lowered (only f32 and f64 compute)",
                        self.k.name
                    )));
                }
            },
            ScalarExpr::ConstInt(v, ty) => const_int(*v, *ty, &self.k.name)?,
            ScalarExpr::Local(i) => self.local_name(*i),
            ScalarExpr::Exec(id) => exec_id(*id, &self.k.name)?,
            ScalarExpr::Add(a, b) => self.arith(a, b, t, "+")?,
            ScalarExpr::Sub(a, b) => self.arith(a, b, t, "-")?,
            ScalarExpr::Mul(a, b) => self.arith(a, b, t, "*")?,
            ScalarExpr::Div(a, b) => {
                if !is_float(t) {
                    return Err(refuse(format!(
                        "kernel `{}`: integer `Div` is not lowered yet (division by zero and overflow have a defined trap in the IR)",
                        self.k.name
                    )));
                }
                format!("({} / {})", self.ex(a)?, self.ex(b)?)
            }
            ScalarExpr::Unary(op, x) if float_unary(*op, t).is_some() => {
                let f = float_unary(*op, t).unwrap_or_default();
                format!("({f}({}))", self.ex(x)?)
            }
            ScalarExpr::Binary(
                op @ (BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor),
                a,
                b,
            ) if matches!(t, ElementKind::I32 | ElementKind::U32 | ElementKind::I64) => {
                let sym = match op {
                    BinaryOp::BitAnd => "&",
                    BinaryOp::BitOr => "|",
                    _ => "^",
                };
                let c = type_name(t).unwrap_or_default();
                format!("(({c})(({}) {sym} ({})))", self.ex(a)?, self.ex(b)?)
            }
            ScalarExpr::Binary(op, a, b) if op.is_cmp() => {
                for x in [a, b] {
                    let xt = self.scalar_ty(x)?;
                    if half_ctype(xt).is_some() {
                        return Err(refuse(format!(
                            "kernel `{}`: a comparison of {xt:?} values is not lowered",
                            self.k.name
                        )));
                    }
                }
                let sym = match op {
                    BinaryOp::CmpEq => "==",
                    BinaryOp::CmpNe => "!=",
                    BinaryOp::CmpLt => "<",
                    BinaryOp::CmpLe => "<=",
                    BinaryOp::CmpGt => ">",
                    _ => ">=",
                };
                let c = type_name(self.k.compute).ok_or_else(|| {
                    refuse(format!(
                        "kernel `{}`: no CUDA spelling for the compute type",
                        self.k.name
                    ))
                })?;
                format!("(({c})(({}) {sym} ({})))", self.ex(a)?, self.ex(b)?)
            }
            ScalarExpr::Cast(x, spec) => {
                let from = self.scalar_ty(x)?;
                spelled(typed::cast(self.ex(x)?, from, *spec))?
            }
            ScalarExpr::IntOp3(op, a, b, c) => {
                crate::int_op3::spell(*op, &self.ex(a)?, &self.ex(b)?, &self.ex(c)?)
            }
            other => {
                return Err(refuse(format!(
                    "kernel `{}`: expression node `{}` is not lowered by the CUDA backend yet",
                    self.k.name,
                    variant_name(&format!("{other:?}"))
                )));
            }
        })
    }

    /// A 16-bit float statement the native half operations spell exactly: one `+`, `-` or `*` of two locals (`__hadd`,
    /// `__hsub`, `__hmul`), or the fused `a * b + c` of three locals (`__hfma`, one rounding like the IR's one rounding per
    /// statement), each operand a local or the native `__habs` of one. The printed text is the native calls alone: no conversion line. Anything else on a half value (a longer
    /// expression, a comparison, a cast) is `None` and stays declined by the caller.
    fn half_op(&self, e: &ScalarExpr) -> Option<String> {
        // An operand is a local, or the native absolute value of one (`__habs`, exact, no conversion).
        let local = |x: &ScalarExpr| match x {
            ScalarExpr::Local(i) => Some(self.local_name(*i)),
            ScalarExpr::Unary(UnaryOp::Abs, y) => match &**y {
                ScalarExpr::Local(i) => Some(format!("__habs({})", self.local_name(*i))),
                _ => None,
            },
            _ => None,
        };
        let product = |x: &ScalarExpr| match x {
            ScalarExpr::Mul(a, b) => Some((local(a)?, local(b)?)),
            _ => None,
        };
        match e {
            ScalarExpr::Add(a, b) => {
                if let (Some((x, y)), Some(z)) = (product(a), local(b)) {
                    return Some(format!("__hfma({x}, {y}, {z})"));
                }
                if let (Some(z), Some((x, y))) = (local(a), product(b)) {
                    return Some(format!("__hfma({x}, {y}, {z})"));
                }
                Some(format!("__hadd({}, {})", local(a)?, local(b)?))
            }
            ScalarExpr::Sub(a, b) => Some(format!("__hsub({}, {})", local(a)?, local(b)?)),
            ScalarExpr::Mul(a, b) => Some(format!("__hmul({}, {})", local(a)?, local(b)?)),
            _ => None,
        }
    }

    fn arith(
        &self,
        a: &ScalarExpr,
        b: &ScalarExpr,
        t: ElementKind,
        op: &str,
    ) -> Result<String, LowerError> {
        let (x, y) = (self.ex(a)?, self.ex(b)?);
        Ok(if is_signed_int(t) {
            // C signed overflow is undefined; the IR wraps. Compute in the unsigned type and convert back.
            let (c, u) = (type_name(t).unwrap_or_default(), unsigned_of(t));
            format!("(({c})(({u})({x}) {op} ({u})({y})))")
        } else {
            format!("({x} {op} {y})")
        })
    }

    /// The C lvalue of `place`, after emitting its address math and bounds checks (a `{ ... }` scope is the caller's).
    fn place(&mut self, place: &Place) -> Result<String, LowerError> {
        match place {
            Place::Logical { buffer, coords } => {
                let rank = match &self.k.params[*buffer as usize].kind {
                    ParamKind::Buffer { rank, .. } => *rank,
                    _ => None,
                };
                if rank.is_some_and(|r| usize::from(r) != coords.len()) {
                    return Err(refuse(format!(
                        "kernel `{}`: place on buffer {buffer} has {} coordinates, its declared rank is {}",
                        self.k.name,
                        coords.len(),
                        rank.unwrap_or(0)
                    )));
                }
                let o = self.tmp("o");
                self.line(&format!("long long {o} = a.b{buffer}_base;"));
                for (d, c) in coords.iter().enumerate() {
                    let v = self.ex(c)?;
                    self.line(&format!(
                        "{{ long long c = (long long)({v}); if (c < 0 || c >= a.b{buffer}_shape[{d}]) __trap(); {o} += c * a.b{buffer}_stride[{d}]; }}"
                    ));
                }
                Ok(format!("p{buffer}[{o}]"))
            }
            Place::Alloc { alloc, index } => {
                let decl = &self.k.allocs[*alloc as usize];
                let n = match decl.extent {
                    Extent::Static(n) => n.to_string(),
                    Extent::Param(local) if matches!(decl.space, MemorySpace::Shared) => {
                        format!("(long long)({})", self.local_name(local))
                    }
                    _ => {
                        return Err(refuse(format!(
                            "kernel `{}`: allocation `{}` has a dynamic extent (not lowered yet)",
                            self.k.name, decl.name
                        )));
                    }
                };
                let prefix = match decl.space {
                    MemorySpace::Shared => "sh",
                    // A per-thread register array (ROADMAP S12a-4).
                    MemorySpace::Private => "pv",
                    other => {
                        return Err(refuse(format!(
                            "kernel `{}`: an ordinary access to allocation `{}` ({other:?}) is not lowered",
                            self.k.name, decl.name
                        )));
                    }
                };
                let v = self.ex(index)?;
                let o = self.tmp("i");
                self.line(&format!("long long {o} = (long long)({v});"));
                self.line(&format!("if ({o} < 0 || {o} >= {n}) __trap();"));
                Ok(format!("{prefix}{alloc}[{o}]"))
            }
            Place::Raw {
                buffer,
                byte_offset,
                elem,
            } => {
                let (addr, t) = self.raw_addr(*buffer, byte_offset, *elem)?;
                Ok(format!("(*(({t}*)({addr})))"))
            }
            Place::Ptr { local, offset } => {
                self.pointer_decl(*local)?;
                let v = self.ex(offset)?;
                Ok(format!("l{local}[(long long)({v})]"))
            }
            other => Err(refuse(format!(
                "kernel `{}`: place `{}` is not lowered yet",
                self.k.name,
                variant_name(&format!("{other:?}"))
            ))),
        }
    }

    /// The pointee kind of an indexed access through a `ClusterShared` pointer local, if `place` is one.
    fn cluster_pointee(&self, place: &Place) -> Option<ElementKind> {
        let Place::Ptr { local, .. } = place else {
            return None;
        };
        let d = &self.k.locals[*local as usize];
        (d.pointer == Some(MemorySpace::ClusterShared) && d.array.is_none()).then_some(d.elem)
    }

    /// `place` as an access spelled `ld/st.shared::cluster`: the pointer local and the register form of `elem`. Narrower
    /// element kinds keep the generic dereference.
    fn cluster_access(&self, place: &Place, elem: ElementKind) -> Option<(u32, ClusterWord)> {
        let Place::Ptr { local, .. } = place else {
            return None;
        };
        (self.cluster_pointee(place)? == elem)
            .then(|| cluster_word(elem))
            .flatten()
            .map(|w| (*local, w))
    }

    /// The `.shared::cluster` window address of `place`, from its generic pointer (`cvta.to`, sm_90).
    fn cluster_address(&mut self, place: &Place, ptr: u32) -> Result<String, LowerError> {
        let lv = self.place(place)?;
        debug_assert!(lv.starts_with(&format!("l{ptr}[")));
        let sa = self.tmp("ca");
        self.line(&format!("unsigned long long {sa};"));
        self.line(&format!(
            "asm volatile(\"cvta.to.shared::cluster.u64 %0, %1;\" : \"=l\"({sa}) : \"l\"((unsigned long long)&{lv}));"
        ));
        self.cluster_shared_used = true;
        self.flagged = true;
        Ok(sa)
    }

    /// `bar.sync id, count` (`Named`) and `bar.arrive id, count` (`NamedArrive`) on a `Block`: `count` threads, whole warps, arrive at
    /// barrier `id` (0 to 15). Spelled exactly: the statement is never a `__syncthreads()`, which would wait for the wrong threads.
    fn named_barrier(&mut self, scope: Scope, kind: &BarrierKind) -> Result<(), LowerError> {
        let (op, id, count) = match kind {
            BarrierKind::Named { id, count } => ("bar.sync", *id, *count),
            BarrierKind::NamedArrive { id, count } => ("bar.arrive", *id, *count),
            _ => unreachable!("the caller passes a named kind"),
        };
        let name = &self.k.name;
        let threads = self.k.launch.map_or(0, |l| l.block.iter().product::<u32>());
        if !matches!(scope, Scope::Block)
            || id > 15
            || count == 0
            || count % 32 != 0
            || count > threads
        {
            return Err(refuse(format!(
                "kernel `{name}`: `Barrier` {kind:?} in {scope:?} scope: a named barrier is a `Block` one with id 0 to 15 and a count that is whole warps within the block's {threads} threads"
            )));
        }
        self.line(&format!(
            "asm volatile(\"{op} %0, %1;\" :: \"n\"({id}), \"n\"({count}) : \"memory\");"
        ));
        Ok(())
    }

    /// `cp.async` of `elems` consecutive elements, global to `Shared` (PTX `cp.async.ca`; sm_80 or newer). Exact, so every
    /// condition the hardware needs that the IR does not guarantee is checked and traps: bounds of the whole run, a unit
    /// innermost stride on the source, and the natural alignment of both addresses.
    /// `cp.async` of `elems` elements (ROADMAP U13). `valid` (`src-size`): only that many source elements are read and the rest
    /// of the destination is zero-filled by the hardware; `0` reads nothing, so the source place is then NOT evaluated (it
    /// may point anywhere, even out of range). `cache`: `.ca` (default) or `.cg` (16 byte copies only). `l2_prefetch`:
    /// `.L2::64B`, `128B` or `256B`.
    fn copy_async(
        &mut self,
        dst: &Place,
        src: &Place,
        elems: u32,
        valid: Option<&ScalarExpr>,
        cache: CacheHint,
        l2_prefetch: Option<u32>,
    ) -> Result<(), LowerError> {
        let (Place::Alloc { alloc, index }, Place::Logical { buffer, coords }) = (dst, src) else {
            return Err(refuse(format!(
                "kernel `{}`: `CopyAsync` between these places is not lowered (a `Shared` allocation from a global buffer is)",
                self.k.name
            )));
        };
        let elem = self.k.allocs[*alloc as usize].elem;
        let esize = size_align(elem).unwrap_or(0);
        let bytes = esize * elems;
        if !matches!(bytes, 4 | 8 | 16) {
            return Err(refuse(format!(
                "kernel `{}`: `CopyAsync` of {elems} x {elem:?} is {bytes} bytes (cp.async moves 4, 8 or 16)",
                self.k.name
            )));
        }
        let op = match cache {
            CacheHint::Auto | CacheHint::All => "ca",
            CacheHint::Global if bytes == 16 => "cg",
            CacheHint::Global => {
                return Err(refuse(format!(
                    "kernel `{}`: `CopyAsync` with the `.cg` cache operator copies 16 bytes only, this is {bytes}",
                    self.k.name
                )));
            }
            _ => {
                return Err(refuse(format!(
                    "kernel `{}`: `CopyAsync` cache hint {cache:?} is not lowered",
                    self.k.name
                )));
            }
        };
        let prefetch = match l2_prefetch {
            None => String::new(),
            Some(n @ (64 | 128 | 256)) => format!(".L2::{n}B"),
            Some(n) => {
                return Err(refuse(format!(
                    "kernel `{}`: `CopyAsync` L2 prefetch of {n} bytes (cp.async takes 64, 128 or 256)",
                    self.k.name
                )));
            }
        };
        let Extent::Static(n) = self.k.allocs[*alloc as usize].extent else {
            return Err(refuse(format!(
                "kernel `{}`: `CopyAsync` into a dynamic allocation is not lowered yet",
                self.k.name
            )));
        };
        self.async_used = true;
        self.flagged = true;
        let tn = type_name(elem).unwrap_or_default();
        self.line("{");
        self.depth += 1;
        if let Some(v) = valid {
            // Predicated copy: `_v` source elements are read, the rest of the destination is zero-filled by `src-size`.
            let s = self.place(dst)?;
            let ve = self.ex(v)?;
            self.line(&format!("long long _v = (long long)({ve});"));
            self.line(&format!("if (_v < 0 || _v > {elems}) __trap();"));
            self.line(&format!("unsigned _n = (unsigned)_v * {esize}u;"));
            self.line(&format!(
                "const {tn}* _g = &p{buffer}[0]; unsigned _s = (unsigned)__cvta_generic_to_shared(&{s});"
            ));
            self.line(&format!("if (_s & {}) __trap();", bytes - 1));
            // `_v == 0` reads nothing: the source place is not evaluated (it may be out of range).
            self.line("if (_v > 0) {");
            self.depth += 1;
            let g = self.place(src)?;
            let last = coords.len() - 1;
            let c = self.ex(&coords[last])?;
            self.line(&format!(
                "if (a.b{buffer}_stride[{last}] != 1 || (long long)({c}) + _v > a.b{buffer}_shape[{last}]) __trap();"
            ));
            self.line(&format!("_g = &{g};"));
            self.line(&format!(
                "if (((unsigned long long)_g) & {}) __trap();",
                bytes - 1
            ));
            self.depth -= 1;
            self.line("}");
            let i = self.ex(index)?;
            self.line(&format!("if ((long long)({i}) + {elems} > {n}) __trap();"));
            self.line(&format!(
                "asm volatile(\"cp.async.{op}.shared.global{prefetch} [%0], [%1], %2, %3;\" :: \"r\"(_s), \"l\"(_g), \"n\"({bytes}), \"r\"(_n) : \"memory\");"
            ));
        } else {
            let g = self.place(src)?;
            let s = self.place(dst)?;
            if elems > 1 {
                let last = coords.len() - 1;
                let c = self.ex(&coords[last])?;
                self.line(&format!(
                    "if (a.b{buffer}_stride[{last}] != 1 || (long long)({c}) + {elems} > a.b{buffer}_shape[{last}]) __trap();"
                ));
                let i = self.ex(index)?;
                self.line(&format!("if ((long long)({i}) + {elems} > {n}) __trap();"));
            }
            self.line(&format!(
                "const {tn}* _g = &{g}; unsigned _s = (unsigned)__cvta_generic_to_shared(&{s});"
            ));
            self.line(&format!(
                "if ((((unsigned long long)_g) | (unsigned long long)_s) & {}) __trap();",
                bytes - 1
            ));
            self.line(&format!(
                "asm volatile(\"cp.async.{op}.shared.global{prefetch} [%0], [%1], %2;\" :: \"r\"(_s), \"l\"(_g), \"n\"({bytes}) : \"memory\");"
            ));
        }
        self.depth -= 1;
        self.line("}");
        Ok(())
    }

    /// A `Subgroup`-scope collective as a warp collective with the full mask (the subgroup of an NVIDIA target is a warp of 32).
    fn collective(
        &mut self,
        kind: &CollectiveKind,
        value: &ScalarExpr,
        result: u32,
        scope: Scope,
    ) -> Result<(), LowerError> {
        let name = &self.k.name;
        if !matches!(scope, Scope::Subgroup) {
            return Err(refuse(format!(
                "kernel `{name}`: a {scope:?}-scope `Collective` is not lowered yet (stage 3 lowers the subgroup, a warp of 32)"
            )));
        }
        let threads = self.k.launch.map_or(0, |l| l.block.iter().product::<u32>());
        if threads == 0 || !threads.is_multiple_of(32) {
            return Err(refuse(format!(
                "kernel `{name}`: a subgroup `Collective` needs a block of a multiple of 32 threads, got {threads}"
            )));
        }
        let t = self.scalar_ty(value)?;
        let tn = value_ctype(t).unwrap_or_default();
        let half = half_ctype(t).is_some();
        let v = self.ex(value)?;
        let m = "0xffffffffu";
        // A shuffle moves a 16-bit float as its bits (`__shfl*_sync` has no half overload, and a trip through `float` would not keep a
        // NaN payload): `wire` is what goes into the intrinsic, `unwire` what comes out.
        let wire = |x: &str| match t {
            ElementKind::F16 => format!("(unsigned int)__half_as_ushort({x})"),
            ElementKind::Bf16 => format!("(unsigned int)__bfloat16_as_ushort({x})"),
            _ => x.to_string(),
        };
        let unwire = |y: String| match t {
            ElementKind::F16 => format!("__ushort_as_half((unsigned short)({y}))"),
            ElementKind::Bf16 => format!("__ushort_as_bfloat16((unsigned short)({y}))"),
            _ => y,
        };
        let sv = wire("_v");
        let lane = "((threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.x * blockDim.y) & 31u)";
        // `x op y` for a fold, wrapping on signed integers.
        let fold = |op: ReduceOp, x: &str, y: &str| -> Result<String, LowerError> {
            let sym = match op {
                ReduceOp::Sum => Some("+"),
                ReduceOp::And => Some("&"),
                ReduceOp::Or => Some("|"),
                ReduceOp::Xor => Some("^"),
                _ => None,
            };
            Ok(match (op, sym) {
                // A half `Max` / `Min` picks an operand (its bits unchanged), compared as `float`, NaN propagating as below.
                (ReduceOp::Max | ReduceOp::Min, _) if half => {
                    let cmp = if matches!(op, ReduceOp::Max) {
                        ">"
                    } else {
                        "<"
                    };
                    format!(
                        "((float)({x}) != (float)({x}) ? ({x}) : ((float)({y}) != (float)({y}) ? ({y}) : (((float)({x}) {cmp} (float)({y})) ? ({x}) : ({y}))))"
                    )
                }
                // A half `Sum` / `Prod` step rounds once to the value type (the oracle's rule): the `float` result of two halves is exact
                // or rounds without a double-rounding error, so one narrowing gives the correctly rounded step.
                (ReduceOp::Sum | ReduceOp::Prod, _) if half => {
                    let s = if matches!(op, ReduceOp::Sum) {
                        "+"
                    } else {
                        "*"
                    };
                    let narrow = if t == ElementKind::F16 {
                        "__float2half"
                    } else {
                        "__float2bfloat16"
                    };
                    format!("{narrow}((float)({x}) {s} (float)({y}))")
                }
                (_, _) if half => {
                    return Err(refuse(format!(
                        "kernel `{name}`: a collective fold `{op:?}` of {t:?} is not lowered"
                    )));
                }
                // A float `Max` / `Min` fold propagates NaN (the oracle's rule, `kernel_collective.rs`: a NaN anywhere in the fold gives
                // NaN, as the reductions do). Per lane and per step, no vote and no extra collective: a NaN operand is the result, else the
                // larger / smaller one. `x` and `y` are plain identifiers here, so the repeats are free. Signed zeros are not pinned (PM
                // ruling B): `-0.0` and `+0.0` compare equal, so either may win.
                (ReduceOp::Max | ReduceOp::Min, _) if is_float(t) => {
                    let cmp = if matches!(op, ReduceOp::Max) {
                        ">"
                    } else {
                        "<"
                    };
                    format!(
                        "(({x}) != ({x}) ? ({x}) : (({y}) != ({y}) ? ({y}) : ((({x}) {cmp} ({y})) ? ({x}) : ({y}))))"
                    )
                }
                (ReduceOp::Max, _) => format!("(({x}) > ({y}) ? ({x}) : ({y}))"),
                (ReduceOp::Min, _) => format!("(({x}) < ({y}) ? ({x}) : ({y}))"),
                // `Prod`: wrapping on a signed integer (through the unsigned type, as `Sum`), plain `*` on an unsigned integer and a float.
                (ReduceOp::Prod, _) if is_signed_int(t) => {
                    let u = unsigned_of(t);
                    format!("(({tn})(({u})({x}) * ({u})({y})))")
                }
                (ReduceOp::Prod, _) => format!("(({x}) * ({y}))"),
                (_, Some(s)) if is_signed_int(t) && matches!(op, ReduceOp::Sum) => {
                    let u = unsigned_of(t);
                    format!("(({tn})(({u})({x}) {s} ({u})({y})))")
                }
                (_, Some(s)) => format!("(({x}) {s} ({y}))"),
                _ => {
                    return Err(refuse(format!(
                        "kernel `{name}`: a collective fold `{op:?}` is not lowered"
                    )));
                }
            })
        };
        let unsigned_operand = |e: &ScalarExpr| -> Result<String, LowerError> {
            if self.scalar_ty(e)? != ElementKind::U32 {
                return Err(refuse(format!(
                    "kernel `{name}`: a shuffle distance or mask must be a u32 (a signed one has a different meaning off the ends of the warp)"
                )));
            }
            self.ex(e)
        };
        let r = format!("l{result}");
        let mut body = Vec::new();
        let rt = match kind {
            CollectiveKind::Shuffle { mode, operand } => {
                let call = match mode {
                    ShuffleMode::Idx => {
                        format!("__shfl_sync({m}, {sv}, (int)({}), 32)", self.ex(operand)?)
                    }
                    ShuffleMode::Up => {
                        format!(
                            "__shfl_up_sync({m}, {sv}, {}, 32)",
                            unsigned_operand(operand)?
                        )
                    }
                    ShuffleMode::Down => {
                        format!(
                            "__shfl_down_sync({m}, {sv}, {}, 32)",
                            unsigned_operand(operand)?
                        )
                    }
                    ShuffleMode::Xor => format!(
                        "__shfl_xor_sync({m}, {sv}, (int)({}), 32)",
                        unsigned_operand(operand)?
                    ),
                    other => {
                        return Err(refuse(format!(
                            "kernel `{name}`: shuffle mode `{other:?}` is not lowered"
                        )));
                    }
                };
                body.push(format!("{r} = {};", unwire(call)));
                tn.clone()
            }
            CollectiveKind::Broadcast { lane: l } => {
                let call = format!("__shfl_sync({m}, {sv}, (int)({}), 32)", self.ex(l)?);
                body.push(format!("{r} = {};", unwire(call)));
                tn.clone()
            }
            CollectiveKind::Vote(vk) => {
                let f = match vk {
                    VoteKind::All => format!("(unsigned int)__all_sync({m}, _v != 0)"),
                    VoteKind::Any => format!("(unsigned int)__any_sync({m}, _v != 0)"),
                    VoteKind::Ballot => format!("__ballot_sync({m}, _v != 0)"),
                    other => {
                        return Err(refuse(format!(
                            "kernel `{name}`: vote `{other:?}` is not lowered"
                        )));
                    }
                };
                body.push(format!("{r} = {f};"));
                "unsigned int".to_string()
            }
            CollectiveKind::Reduce(op) => {
                // Butterfly: every lane ends with the fold of the whole warp.
                body.push(format!(
                    "for (int _o = 16; _o > 0; _o >>= 1) {{ {tn} _n = {}; _v = {}; }}",
                    unwire(format!("__shfl_xor_sync({m}, {sv}, _o, 32)")),
                    fold(*op, "_v", "_n")?
                ));
                body.push(format!("{r} = _v;"));
                tn.clone()
            }
            CollectiveKind::Scan { op, exclusive } => {
                // Hillis-Steele inclusive scan by `shfl_up`; an exclusive one shifts it by a lane and gives lane 0 the identity.
                body.push(format!(
                    "for (unsigned _o = 1u; _o < 32u; _o <<= 1) {{ {tn} _n = {}; if ({lane} >= _o) _v = {}; }}",
                    unwire(format!("__shfl_up_sync({m}, {sv}, _o, 32)")),
                    fold(*op, "_v", "_n")?
                ));
                if *exclusive {
                    // Lane 0 of an exclusive scan is the fold's identity (the oracle's rule, unpopped 0.58.4): 0 for Sum/Or/Xor, all ones for
                    // And, 1 for Prod, the type's minimum for an integer Max and its maximum for an integer Min, and `-inf` / `+inf` for a
                    // float Max / Min (spelled by bit pattern: no `INFINITY` macro is assumed in the NVRTC source).
                    let ident = match op {
                        // The half identities by bit pattern: +0, 1, -inf, +inf.
                        ReduceOp::Sum | ReduceOp::Prod | ReduceOp::Max | ReduceOp::Min if half => {
                            let (one, neg_inf, inf) = if t == ElementKind::F16 {
                                (0x3c00u16, 0xfc00u16, 0x7c00u16)
                            } else {
                                (0x3f80, 0xff80, 0x7f80)
                            };
                            let bits = match op {
                                ReduceOp::Prod => one,
                                ReduceOp::Max => neg_inf,
                                ReduceOp::Min => inf,
                                _ => 0,
                            };
                            unwire(format!("{bits:#06x}u"))
                        }
                        ReduceOp::Sum | ReduceOp::Or | ReduceOp::Xor => format!("({tn})0"),
                        ReduceOp::And => format!("({tn})(~({tn})0)"),
                        ReduceOp::Prod => format!("({tn})1"),
                        ReduceOp::Max | ReduceOp::Min if is_float(t) => {
                            let neg = matches!(op, ReduceOp::Max);
                            match (t, neg) {
                                (ElementKind::F32, true) => "__int_as_float(0xff800000)".to_string(),
                                (ElementKind::F32, false) => "__int_as_float(0x7f800000)".to_string(),
                                (_, true) => "__longlong_as_double(0xfff0000000000000ll)".to_string(),
                                (_, false) => "__longlong_as_double(0x7ff0000000000000ll)".to_string(),
                            }
                        }
                        ReduceOp::Max | ReduceOp::Min => int_extreme(t, matches!(op, ReduceOp::Min), &tn)
                            .ok_or_else(|| {
                                refuse(format!(
                                    "kernel `{name}`: an exclusive `{op:?}` scan of {t:?} has no lowered identity"
                                ))
                            })?,
                        _ => {
                            return Err(refuse(format!(
                                "kernel `{name}`: an exclusive `{op:?}` scan has no identity"
                            )));
                        }
                    };
                    body.push(format!(
                        "{{ {tn} _x = {}; _v = ({lane} == 0u) ? {ident} : _x; }}",
                        unwire(format!("__shfl_up_sync({m}, {sv}, 1u, 32)"))
                    ));
                }
                body.push(format!("{r} = _v;"));
                tn.clone()
            }
            other => {
                return Err(refuse(format!(
                    "kernel `{name}`: collective `{}` is not lowered yet",
                    variant_name(&format!("{other:?}"))
                )));
            }
        };
        self.flagged = true;
        self.line(&format!("{rt} {r};"));
        self.line("{");
        self.depth += 1;
        self.line(&format!("{tn} _v = ({tn})({v});"));
        for l in body {
            self.line(&l);
        }
        self.depth -= 1;
        self.line("}");
        Ok(())
    }

    /// The checked address of `elem` at `byte_offset` bytes from the first element of buffer `buffer` (`Place::Raw`): byte 0 is the view
    /// origin and strides are ignored. A misaligned or out-of-range offset traps, as in the interpreter. Returns the address as a
    /// `char*` expression and the C type of `elem`. The offset is used as the IR states it: nothing is masked or rewritten here.
    fn raw_addr(
        &mut self,
        buffer: u32,
        byte_offset: &ScalarExpr,
        elem: ElementKind,
    ) -> Result<(String, String), LowerError> {
        let (rank, belem) = match &self.k.params[buffer as usize].kind {
            ParamKind::Buffer { rank, elem, .. } => (*rank, *elem),
            _ => {
                return Err(refuse(format!(
                    "kernel `{}`: a raw place on parameter {buffer}, which is not a buffer",
                    self.k.name
                )));
            }
        };
        let (Some(rank), Some(t), Some(bt)) = (rank, alloc_ctype(elem), alloc_ctype(belem)) else {
            return Err(refuse(format!(
                "kernel `{}`: a raw place on buffer {buffer} needs a declared rank and C spellings for both element types",
                self.k.name
            )));
        };
        let size = format!("sizeof({t})");
        let v = self.ex(byte_offset)?;
        let o = self.tmp("r");
        let extent: String = (0..rank)
            .map(|d| format!("a.b{buffer}_shape[{d}]"))
            .collect::<Vec<_>>()
            .join(" * ");
        let extent = if rank == 0 { "1".to_string() } else { extent };
        self.line(&format!("long long {o} = (long long)({v});"));
        self.line(&format!(
            "if ({o} < 0 || {o} % (long long){size} != 0 || {o} + (long long){size} > ({extent}) * (long long)sizeof({bt})) __trap();"
        ));
        Ok((
            format!("(const char*)(p{buffer} + a.b{buffer}_base) + {o}"),
            t,
        ))
    }

    /// `AtomicCas` on a raw `U32` word: CUDA's `atomicCAS`, which is relaxed and holds at device scope (so for any narrower scope too).
    /// Every other element type, a stronger memory order and a cluster scope are refused by name.
    fn atomic_cas_raw(
        &mut self,
        place: &Place,
        expected: &ScalarExpr,
        desired: &ScalarExpr,
        old: Option<u32>,
        order: MemoryOrder,
        scope: Scope,
    ) -> Result<(), LowerError> {
        let Place::Raw {
            buffer,
            byte_offset,
            elem: ElementKind::U32,
        } = place
        else {
            return Err(refuse(format!(
                "kernel `{}`: statement `AtomicCas` is not lowered by the CUDA backend yet (only a raw `U32` word, `Place::Raw`)",
                self.k.name
            )));
        };
        if !matches!(order, MemoryOrder::Relaxed) || matches!(scope, Scope::Cluster) {
            return Err(refuse(format!(
                "kernel `{}`: statement `AtomicCas` with order {order:?} at scope {scope:?} is not lowered by the CUDA backend yet (`atomicCAS` is relaxed and device wide)",
                self.k.name
            )));
        }
        let t = "unsigned int";
        if let Some(l) = old {
            self.line(&format!("{t} l{l};"));
        }
        self.line("{");
        self.depth += 1;
        let (addr, _) = self.raw_addr(*buffer, byte_offset, ElementKind::U32)?;
        let (e, d) = (self.ex(expected)?, self.ex(desired)?);
        let w = self.tmp("w");
        self.line(&format!("{t}* {w} = ({t}*)({addr});"));
        let call = format!("atomicCAS({w}, ({t})({e}), ({t})({d}))");
        match old {
            Some(l) => self.line(&format!("l{l} = {call};")),
            None => self.line(&format!("{call};")),
        }
        self.depth -= 1;
        self.line("}");
        Ok(())
    }

    /// A pointer local of a space this lowering writes: `Global`, `Shared` or `Private`, one pointer (not an array of them).
    fn pointer_decl(&self, local: u32) -> Result<MemorySpace, LowerError> {
        let d = &self.k.locals[local as usize];
        match (d.pointer, d.array) {
            (
                Some(
                    s @ (MemorySpace::Global
                    | MemorySpace::Shared
                    | MemorySpace::Private
                    | MemorySpace::ClusterShared),
                ),
                None,
            ) => Ok(s),
            (Some(other), None) => Err(refuse(format!(
                "kernel `{}`: pointer local {local} in space {other:?} is not lowered by the CUDA backend yet (a written Global, Shared or Private space only)",
                self.k.name
            ))),
            (_, Some(_)) => Err(refuse(format!(
                "kernel `{}`: pointer local {local} is an array of pointers, not a pointer: not lowered by the CUDA backend yet",
                self.k.name
            ))),
            (None, None) => Err(refuse(format!(
                "kernel `{}`: local {local} is not a pointer",
                self.k.name
            ))),
        }
    }

    /// A pointer array local of a space this lowering writes; its length.
    fn pointer_array_decl(&self, local: u32) -> Result<u32, LowerError> {
        let d = &self.k.locals[local as usize];
        match (d.pointer, d.array) {
            (Some(MemorySpace::Global | MemorySpace::Shared | MemorySpace::Private), Some(n)) => {
                Ok(n)
            }
            _ => Err(refuse(format!(
                "kernel `{}`: local {local} is not an array of pointers in a Global, Shared or Private space: not lowered by the CUDA backend yet",
                self.k.name
            ))),
        }
    }

    /// An element of a pointer array: its index is checked against the array's length (a trap, as every checked access here).
    fn ptr_array_at(&mut self, array: u32, index: &ScalarExpr) -> Result<String, LowerError> {
        let n = self.pointer_array_decl(array)?;
        let v = self.ex(index)?;
        let o = self.tmp("i");
        self.line(&format!("long long {o} = (long long)({v});"));
        self.line(&format!("if ({o} < 0 || {o} >= {n}) __trap();"));
        Ok(format!("l{array}[{o}]"))
    }

    /// The C spelling of a `PtrExpr` set into pointer local `dst`: always a native address expression of that local's type.
    fn ptr_expr(&mut self, dst: u32, e: &PtrExpr) -> Result<String, LowerError> {
        match e {
            PtrExpr::Base { base, index } => {
                let i = self.ex(index)?;
                match base {
                    PtrBase::Buffer(b) => {
                        // Element 0 is the view origin and strides are ignored, as for the interpreter's raw access.
                        Ok(format!("(p{b} + a.b{b}_base + (long long)({i}))"))
                    }
                    PtrBase::Alloc(a) => {
                        let decl = &self.k.allocs[*a as usize];
                        let prefix = match decl.space {
                            MemorySpace::Shared => "sh",
                            MemorySpace::Private => "pv",
                            other => {
                                return Err(refuse(format!(
                                    "kernel `{}`: a pointer into allocation `{}` ({other:?}) is not lowered",
                                    self.k.name, decl.name
                                )));
                            }
                        };
                        Ok(format!("({prefix}{a} + (long long)({i}))"))
                    }
                    other => Err(refuse(format!(
                        "kernel `{}`: pointer base `{other:?}` is not lowered",
                        self.k.name
                    ))),
                }
            }
            PtrExpr::Offset { from, by } => {
                self.pointer_decl(*from)?;
                let b = self.ex(by)?;
                Ok(format!("(l{from} + (long long)({b}))"))
            }
            PtrExpr::Select { cond, then, els } => {
                self.pointer_decl(*then)?;
                self.pointer_decl(*els)?;
                let c = self.ex(cond)?;
                Ok(format!("((({c}) != 0) ? l{then} : l{els})"))
            }
            PtrExpr::Element { array, index } => self.ptr_array_at(*array, index),
            // The same element in the `Shared` memory of the block of this cluster with rank `rank` (NVIDIA only, sm_90): `mapa.u64` on
            // the generic address, as the CUDA headers' own cluster mapping does. Only a pointer into `Shared` memory, stated as such,
            // and only into a local declared in the `ClusterShared` space; a pointer that may name any space is never mapped. The rank
            // is the program's own operand, checked against the cluster size (a trap, as the interpreter's out-of-range rank is).
            PtrExpr::Peer { from, rank } => {
                if self.pointer_decl(*from)? != MemorySpace::Shared
                    || self.pointer_decl(dst)? != MemorySpace::ClusterShared
                {
                    return Err(refuse(format!(
                        "kernel `{}`: a cluster peer pointer is lowered from a `Shared` pointer into a `ClusterShared` local only (local {from} to local {dst})",
                        self.k.name
                    )));
                }
                let ty = pointer_ctype(self.k, dst, &self.ptr_const)?;
                let r = self.ex(rank)?;
                let (rk, size, addr) = (self.tmp("rk"), self.tmp("cn"), self.tmp("pa"));
                self.line(&format!("long long {rk} = (long long)({r});"));
                self.line(&format!("unsigned int {size};"));
                self.line(&format!(
                    "asm volatile(\"mov.u32 %0, %%cluster_nctarank;\" : \"=r\"({size}));"
                ));
                self.line(&format!(
                    "if ({rk} < 0 || {rk} >= (long long){size}) __trap();"
                ));
                self.line(&format!("unsigned long long {addr};"));
                self.line(&format!(
                    "asm volatile(\"mapa.u64 %0, %1, %2;\" : \"=l\"({addr}) : \"l\"((unsigned long long)l{from}), \"r\"((unsigned int){rk}));"
                ));
                self.mapa_used = true;
                self.flagged = true;
                Ok(format!("(({ty})({addr}))"))
            }
            PtrExpr::FromInt { value } => {
                // The integer is the real address a `PtrToInt` produced in this launch: converted back, never looked up or reconstructed.
                let ty = pointer_ctype(self.k, dst, &self.ptr_const)?;
                // Only the integer itself converts back: arithmetic on a `U64` is not lowered, so it is refused by `ex` below.
                let v = match value {
                    ScalarExpr::Local(l)
                        if self.k.locals[*l as usize].elem == ElementKind::U64
                            && self.scalar_local[*l as usize].is_none() =>
                    {
                        format!("l{l}")
                    }
                    other => self.ex(other)?,
                };
                Ok(format!("(({ty})(unsigned long long)({v}))"))
            }
            other => Err(refuse(format!(
                "kernel `{}`: statement `SetPtr` with the pointer expression `{}` is not lowered by the CUDA backend yet (a host pointer array, an array element and an integer-to-pointer conversion)",
                self.k.name,
                variant_name(&format!("{other:?}"))
            ))),
        }
    }

    fn block(&mut self, b: &Block) -> Result<(), LowerError> {
        for s in &b.0 {
            self.stmt(s)?;
        }
        Ok(())
    }

    fn scope(&mut self, b: &Block) -> Result<(), LowerError> {
        self.depth += 1;
        let r = self.block(b);
        self.depth -= 1;
        r
    }

    fn stmt(&mut self, s: &Stmt) -> Result<(), LowerError> {
        match s {
            Stmt::Let { local, init } => {
                let t = self.local_ctype(*local)?;
                let v = self.ex(init)?;
                self.line(&format!("{t} l{local} = ({t})({v});"));
            }
            Stmt::Call {
                callee,
                args,
                result,
            } => self.call_fn(*callee, args, *result)?,
            Stmt::Assign { local, value } => {
                if self.scalar_local[*local as usize].is_some() {
                    return Err(refuse(format!(
                        "kernel `{}`: assignment to a parameter local",
                        self.k.name
                    )));
                }
                let t = self.local_ctype(*local)?;
                let v = self.ex(value)?;
                self.line(&format!("l{local} = ({t})({v});"));
            }
            Stmt::Load { local, place }
                if is_nibble(self.k.locals[*local as usize].elem)
                    && matches!(place, Place::Logical { buffer, .. }
                        if matches!(&self.k.params[*buffer as usize].kind,
                            ParamKind::Buffer { elem, .. } if *elem == self.k.locals[*local as usize].elem)) =>
            {
                let signed = self.k.locals[*local as usize].elem == ElementKind::I4;
                self.line(&format!("int l{local};"));
                self.line("{");
                self.depth += 1;
                let lv = self.place(place)?;
                let (base, idx) = lv
                    .split_once('[')
                    .map(|(b, r)| (b.to_string(), r.trim_end_matches(']').to_string()))
                    .expect("a logical place prints `p<n>[<offset>]`");
                let nib = format!("(({base}[{idx} >> 1] >> (({idx} & 1) * 4)) & 15)");
                if signed {
                    self.line(&format!("l{local} = (int)({nib} ^ 8) - 8;"));
                } else {
                    self.line(&format!("l{local} = (int){nib};"));
                }
                self.depth -= 1;
                self.line("}");
            }
            Stmt::Load { local, place }
                if self
                    .cluster_access(place, self.k.locals[*local as usize].elem)
                    .is_some() =>
            {
                let elem = self.k.locals[*local as usize].elem;
                let t = self.local_ctype(*local)?;
                self.line(&format!("{t} l{local};"));
                self.line("{");
                self.depth += 1;
                let (ptr, a) = self
                    .cluster_access(place, elem)
                    .expect("the guard found one");
                let sa = self.cluster_address(place, ptr)?;
                let v = self.tmp("cv");
                self.line(&format!("{} {v};", a.ctype));
                self.line(&format!(
                    "asm volatile(\"ld.shared::cluster.b{} %0, [%1];\" : \"={}\"({v}) : \"l\"({sa}) : \"memory\");",
                    a.bits, a.constraint
                ));
                self.line(&format!("l{local} = ({t}){v};"));
                self.depth -= 1;
                self.line("}");
            }
            Stmt::Load { local, place } => {
                let t = self.local_ctype(*local)?;
                self.line(&format!("{t} l{local};"));
                self.line("{");
                self.depth += 1;
                let lv = self.place(place)?;
                self.line(&format!("l{local} = ({t})({lv});"));
                self.depth -= 1;
                self.line("}");
            }
            Stmt::Store { place, value }
                if self.cluster_pointee(place).and_then(cluster_word).is_some() =>
            {
                let elem = self.cluster_pointee(place).expect("the guard found one");
                let a = cluster_word(elem).expect("the guard found one");
                let lanes: &[ScalarExpr] = match value {
                    ScalarExpr::Pack(lanes) => lanes,
                    one => std::slice::from_ref(one),
                };
                // `st.shared` has `.v2`, and `.v4` for 32-bit types only (`.v8` and `.v4.b64` are global).
                if !matches!((lanes.len(), a.bits), (1 | 2, _) | (4, 32)) {
                    return Err(refuse(format!(
                        "kernel `{}`: a {}-lane store of {elem:?} to cluster shared memory is not lowered (1 or 2 lanes, or 4 lanes of 32 bits)",
                        self.k.name,
                        lanes.len()
                    )));
                }
                self.line("{");
                self.depth += 1;
                let mut regs = Vec::with_capacity(lanes.len());
                for lane in lanes {
                    let v = self.ex(lane)?;
                    let r = self.tmp("cv");
                    self.line(&format!("{0} {r} = ({0})({v});", a.ctype));
                    regs.push(r);
                }
                let (ptr, _) = self
                    .cluster_access(place, elem)
                    .expect("the guard found one");
                let sa = self.cluster_address(place, ptr)?;
                let bytes = lanes.len() as u32 * a.bits / 8;
                if lanes.len() > 1 {
                    self.line(&format!("if ({sa} % {bytes}u) __trap();"));
                }
                let width = match lanes.len() {
                    1 => String::new(),
                    n => format!(".v{n}"),
                };
                let slots: Vec<String> = (1..=lanes.len()).map(|i| format!("%{i}")).collect();
                let list = if lanes.len() == 1 {
                    slots[0].clone()
                } else {
                    format!("{{{}}}", slots.join(", "))
                };
                let inputs: String = regs
                    .iter()
                    .map(|r| format!(", \"{}\"({r})", a.constraint))
                    .collect();
                self.line(&format!(
                    "asm volatile(\"st.shared::cluster{width}.b{} [%0], {list};\" :: \"l\"({sa}){inputs} : \"memory\");",
                    a.bits
                ));
                self.depth -= 1;
                self.line("}");
            }
            Stmt::Store { place, value } => {
                let ty = self.scalar_ty(value)?;
                let t = value_ctype(ty).unwrap_or_default();
                let v = self.ex(value)?;
                self.line("{");
                self.depth += 1;
                let lv = self.place(place)?;
                self.line(&format!("{lv} = ({t})({v});"));
                self.depth -= 1;
                self.line("}");
            }
            Stmt::If { cond, then, els } => {
                let c = self.ex(cond)?;
                self.line(&format!("if (({c}) != 0) {{"));
                self.scope(then)?;
                if els.0.is_empty() {
                    self.line("}");
                } else {
                    self.line("} else {");
                    self.scope(els)?;
                    self.line("}");
                }
            }
            Stmt::For {
                local,
                start,
                end,
                step,
                body,
                // `unroll` is a non-semantic hint (ROADMAP U18) that this emitter does not emit yet; named, not `..`,
                // so the next field unpopped adds to `Stmt::For` is a compile error here again.
                unroll: _,
            } => {
                let t = self.local_ctype(*local)?;
                let ety = self.k.locals[*local as usize].elem;
                let (a, b, c) = (self.tmp("s"), self.tmp("e"), self.tmp("t"));
                let (vs, ve, vt) = (self.ex(start)?, self.ex(end)?, self.ex(step)?);
                self.line("{");
                self.depth += 1;
                self.line(&format!(
                    "{t} {a} = ({t})({vs}); {t} {b} = ({t})({ve}); {t} {c} = ({t})({vt});"
                ));
                self.line(&format!("if ({c} == 0) __trap();"));
                let next = if is_signed_int(ety) {
                    let u = unsigned_of(ety);
                    format!("l{local} = ({t})(({u})l{local} + ({u}){c})")
                } else {
                    format!("l{local} += {c}")
                };
                self.line(&format!(
                    "for ({t} l{local} = {a}; ({c} > 0) ? (l{local} < {b}) : (l{local} > {b}); {next}) {{"
                ));
                self.scope(body)?;
                self.line("}");
                self.depth -= 1;
                self.line("}");
            }
            Stmt::While { cond, body } => {
                let c = self.ex(cond)?;
                self.line(&format!("while (({c}) != 0) {{"));
                self.scope(body)?;
                self.line("}");
            }
            Stmt::CopyAsync {
                dst,
                src,
                elems,
                valid,
                cache,
                l2_prefetch,
            } => self.copy_async(dst, src, *elems, valid.as_ref(), *cache, *l2_prefetch)?,
            Stmt::AsyncCommit => {
                self.async_used = true;
                self.flagged = true;
                self.line("asm volatile(\"cp.async.commit_group;\" ::: \"memory\");");
            }
            Stmt::AsyncWait { pending } => {
                self.async_used = true;
                self.flagged = true;
                self.line(&format!(
                    "asm volatile(\"cp.async.wait_group %0;\" :: \"n\"({pending}) : \"memory\");"
                ));
            }
            Stmt::Collective {
                kind,
                value,
                result,
                scope,
            } => self.collective(kind, value, *result, *scope)?,
            Stmt::LaunchGrid {
                callee,
                grid,
                block,
                stream,
                args,
            } => self.launch_grid((*callee, *block), grid, *stream, args)?,
            Stmt::Break => self.line("break;"),
            Stmt::Continue => self.line("continue;"),
            Stmt::Return => match (self.device_fn, self.k.result) {
                (true, Some(r)) => self.line(&format!("return l{r};")),
                _ => self.line("return;"),
            },
            // A value fact (unpopped 0.64, U50): the IR lets an emitter use it as an optimiser hint and forbids relying on it for anything else,
            // so it is OMITTED: the emitted source of the rest of the kernel is byte-for-byte the same with or without it (a test pins that).
            Stmt::Assume { .. } => {}
            // A scheduling hint (unpopped 0.66, U55) means nothing: the IR says ignoring it is always correct and it is never a fence or a
            // barrier, so it is OMITTED, byte-for-byte as with `Assume` (a test pins that). It is NOT lowered to anything.
            Stmt::ScheduleHint { .. } => {}
            Stmt::Barrier { scope, kind } => {
                // The kind decides the PTX. A named barrier waits for `count` threads, not the block, so it is never a
                // `__syncthreads()`; a kind this crate does not lower is refused, never approximated.
                if matches!(
                    kind,
                    BarrierKind::Named { .. } | BarrierKind::NamedArrive { .. }
                ) {
                    self.named_barrier(*scope, kind)?;
                } else if !matches!(kind, BarrierKind::Full) {
                    return Err(refuse(format!(
                        "kernel `{}`: a `Barrier` of kind {kind:?} is not lowered",
                        self.k.name
                    )));
                } else if matches!(scope, Scope::Block) {
                    self.line("__syncthreads();");
                } else {
                    return Err(refuse(format!(
                        "kernel `{}`: a {scope:?}-scope `Barrier` is not lowered yet (stage 2 lowers the block barrier)",
                        self.k.name
                    )));
                }
            }
            Stmt::ProxyFence { space } => {
                // `fence.proxy.async.shared::cta` orders this thread's earlier generic-proxy writes to shared memory before later
                // async-proxy reads (wgmma, tcgen05, bulk copies). sm_90 and up; `.global` (modelled by the IR since unpopped 0.66.10)
                // has no spelling here and `.shared::cluster` is not modelled; both are refused, never approximated.
                if !matches!(space, MemorySpace::Shared) {
                    return Err(refuse(format!(
                        "kernel `{}`: a `ProxyFence` of {space:?} is not lowered (only `Shared`)",
                        self.k.name
                    )));
                }
                self.line("asm volatile(\"fence.proxy.async.shared::cta;\" ::: \"memory\");");
            }
            // ROADMAP S12a-2: the PLAIN `mbarrier` forms (sm_80 spellings: no `.sem` or `.scope` qualifier, so the default release / acquire at
            // CTA scope; the arrival count is the default, no `ctaMask`, no multicast). `MbarArrive` with a transaction count
            // (`arrive.expect_tx`) and `MbarCompleteTx` are not lowered here (see ROADMAP S12 (a) and (b)).
            Stmt::MbarInit { bar, count } => {
                let addr = self.mbar_addr(bar, "MbarInit")?;
                let c = self.ex(count)?;
                self.mbar_used = true;
                self.line(&format!(
                    "asm volatile(\"mbarrier.init.shared::cta.b64 [%0], %1;\" :: \"r\"({addr}), \"r\"((unsigned int)({c})) : \"memory\");"
                ));
            }
            Stmt::MbarArrive { bar, tx } => {
                let addr = self.mbar_addr(bar, "MbarArrive")?;
                let tx = tx.as_ref().map(|e| self.ex(e)).transpose()?;
                self.mbar_used = true;
                self.line("{");
                self.depth += 1;
                self.line("unsigned long long _st;");
                if let Some(tx) = tx {
                    // The plain `expect_tx` (no multicast, no `ctaMask`): arrive once and add the bytes the phase must see complete.
                    self.bulk_used = true;
                    self.line(&format!(
                        "asm volatile(\"mbarrier.arrive.expect_tx.shared::cta.b64 %0, [%1], %2;\" : \"=l\"(_st) : \"r\"({addr}), \"r\"((unsigned int)({tx})) : \"memory\");"
                    ));
                } else {
                    self.line(&format!(
                        "asm volatile(\"mbarrier.arrive.shared::cta.b64 %0, [%1];\" : \"=l\"(_st) : \"r\"({addr}) : \"memory\");"
                    ));
                }
                self.line("(void)_st;");
                self.depth -= 1;
                self.line("}");
            }
            // ROADMAP S4: the tile load through a host-built tensor map (NVIDIA only, board 619 A). One thread issues it, which the
            // kernel arranges; the box, and so the byte count the barrier completes, is in the map.
            Stmt::CopyTensor {
                dst,
                map,
                coords,
                bar,
                im2col_offsets,
                l2,
                ..
            } => self.copy_tensor(
                dst,
                map,
                coords,
                bar,
                !im2col_offsets.is_empty(),
                l2.is_some(),
            )?,
            // ROADMAP S4: the tile prefetch into L2 (NVIDIA only). It names the map and the coordinates and nothing to wait on.
            Stmt::PrefetchTensor {
                map, coords, l2, ..
            } => self.prefetch_tensor(map, coords, l2.is_some())?,
            // The 1-D prefetch into L2 (NVIDIA only): a run of a global buffer from a place, no destination, no tensor map,
            // no coordinate, completing on nothing.
            Stmt::PrefetchBulk { src, elems } => self.prefetch_bulk(src, *elems)?,
            // An unformatted surface store (`sust.b`, NVIDIA only): the instruction is printed with its boundary mode; x is the
            // element index times the element size in bytes.
            Stmt::SurfaceStore {
                buffer,
                coords,
                layer,
                value,
                boundary,
            } => self.surface_store(*buffer, coords, layer.as_ref(), value, *boundary)?,
            // ROADMAP S4: four rows of a 2-D tensor picked by the program, loaded and stored (NVIDIA only, board 625 A).
            Stmt::GatherTensor {
                dst,
                map,
                col,
                rows,
                bar,
                ..
            } => self.gather_tensor(dst, map, col, rows, bar)?,
            Stmt::ScatterTensor {
                map,
                col,
                rows,
                src,
                ..
            } => self.scatter_tensor(map, col, rows, src)?,
            // ROADMAP S4: changing a tensor map on the device and ordering that change against the tensormap proxy (NVIDIA only).
            Stmt::TensorMapReplace { map, field } => self.tensor_map_replace(map, field)?,
            Stmt::TensorMapFence { scope, acquire } => {
                self.tensor_map_fence(*scope, acquire.as_ref())?
            }
            Stmt::TensorMapCopyFence { dst, src, scope } => {
                self.tensor_map_copy_fence(dst, src, *scope)?
            }
            // ROADMAP S4: the tile store and the reducing store, which complete in this thread's bulk groups (NVIDIA only).
            Stmt::CopyTensorStore {
                dst,
                map,
                coords,
                src,
                reduce,
                im2col,
                l2,
            } => {
                self.copy_tensor_store(*dst, map, coords, src, *reduce, *im2col || l2.is_some())?
            }
            Stmt::BulkCommit => {
                self.bulk_used = true;
                self.flagged = true;
                self.line("asm volatile(\"cp.async.bulk.commit_group;\" ::: \"memory\");");
            }
            Stmt::BulkWait { pending, read } => {
                self.bulk_used = true;
                self.flagged = true;
                // `.read` ends the wait once the older groups have finished reading their `Shared` sources (NVIDIA only).
                let qualifier = if *read { ".read" } else { "" };
                self.line(&format!(
                    "asm volatile(\"cp.async.bulk.wait_group{qualifier} %0;\" :: \"n\"({pending}) : \"memory\");"
                ));
            }
            // Union row CUDA 21: this thread's arrival counts for the phase and every later phase expects one fewer
            // (`mbarrier.arrive_drop`, plain sm_80 spelling, CTA scope). It counts threads only. A barrier that also counts the
            // completion of a copy, a transaction count or a commit is declined by name: the drop's effect on the arrival count a
            // copy's completion shares is not one this lowering states.
            Stmt::MbarArriveDrop { bar } => {
                let addr = self.mbar_addr(bar, "MbarArriveDrop")?;
                self.refuse_drop_on_counting_barrier(bar)?;
                self.mbar_used = true;
                self.line("{");
                self.depth += 1;
                self.line("unsigned long long _st;");
                self.line(&format!(
                    "asm volatile(\"mbarrier.arrive_drop.shared::cta.b64 %0, [%1];\" : \"=l\"(_st) : \"r\"({addr}) : \"memory\");"
                ));
                self.line("(void)_st;");
                self.depth -= 1;
                self.line("}");
            }
            Stmt::MbarWait { bar, parity } => {
                let addr = self.mbar_addr(bar, "MbarWait")?;
                let q = self.ex(parity)?;
                self.mbar_used = true;
                self.line("{");
                self.depth += 1;
                self.line(&format!("unsigned int _par = (unsigned int)({q});"));
                self.line("if (_par > 1u) __trap();");
                // A loop of `mbarrier.test_wait.parity` (sm_80): resume once the phase of that parity has completed. The braces scope the
                // labels, so the statement can appear more than once in a kernel.
                self.line(&format!(
                    "asm volatile(\"{{\\n\\t.reg .pred P1;\\n\\tLAB_WAIT:\\n\\tmbarrier.test_wait.parity.shared::cta.b64 P1, [%0], %1;\\n\\t@P1 bra DONE;\\n\\tbra LAB_WAIT;\\n\\tDONE:\\n\\t}}\" :: \"r\"({addr}), \"r\"(_par) : \"memory\");"
                ));
                self.depth -= 1;
                self.line("}");
            }
            // ROADMAP S12a-1: tensor-memory management. `.cta_group::1` only (the IR does not model a CTA pair); issued by a whole warp
            // (`.sync.aligned`), which the kernel arranges, as the oracle acts on the warp's first lane. Runtime UNVERIFIED on hardware (no
            // sm_100 device on the lane's box): the emitted text is checked by ptxas for `sm_100a` only.
            Stmt::Tcgen05Alloc { d, ncols } => {
                self.tmem_columns(*d, *ncols, "Tcgen05Alloc")?;
                self.tcgen05_used = true;
                self.line("{");
                self.depth += 1;
                self.line(&format!(
                    "unsigned int _s = (unsigned int)__cvta_generic_to_shared(&tm{d});"
                ));
                self.line(&format!(
                    "asm volatile(\"tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\" :: \"r\"(_s), \"r\"({ncols}u) : \"memory\");"
                ));
                self.depth -= 1;
                self.line("}");
            }
            Stmt::Tcgen05Dealloc { d, ncols } => {
                self.tmem_columns(*d, *ncols, "Tcgen05Dealloc")?;
                self.tcgen05_used = true;
                self.line("{");
                self.depth += 1;
                // The address was written by the alloc and published by the kernel's own barrier; read it ordered with the asm.
                self.line(&format!(
                    "unsigned int _t = *(volatile unsigned int*)&tm{d};"
                ));
                self.line(&format!(
                    "asm volatile(\"tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\" :: \"r\"(_t), \"r\"({ncols}u) : \"memory\");"
                ));
                self.depth -= 1;
                self.line("}");
            }
            Stmt::Tcgen05RelinquishPermit => {
                self.tcgen05_used = true;
                self.line("asm volatile(\"tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\" ::: \"memory\");");
            }
            // ROADMAP S12a-4: `tcgen05.ld.32x32b`: each thread reads `count` consecutive columns of ITS lane of the tensor memory into elements
            // `0..count` of its `Private` allocation; warp `w` of the block reaches lanes `32 * (w % 4)`.. (PTX ISA 9.5 9.7.18.8.3: the tensor-memory
            // address carries the lane in bits 31:16 and the column in bits 15:0). The load is asynchronous, so `tcgen05.wait::ld` follows it
            // before the registers are read. Runtime UNVERIFIED on hardware, ptxas for `sm_100a` only.
            Stmt::Tcgen05Ld {
                src,
                col,
                count,
                dst,
                shape,
                pack,
                red,
                compress,
            } => {
                // Only `.32x32b` with none of `.pack::16b`, `.red` and `.spcompress` is built (ROADMAP S12a-4); the
                // other forms are refused by name, never approximated.
                if !shape.is_default() {
                    return Err(refuse(format!(
                        "Tcgen05Ld: the {shape:?} shape is not built (only .32x32b)"
                    )));
                }
                if *pack || red.is_some() || compress.is_some() {
                    return Err(refuse(
                        "Tcgen05Ld: .pack::16b, .red and .spcompress are not built (only the plain load)",
                    ));
                }
                self.tmem_load(*src, col, *count, *dst)?;
            }
            // ROADMAP S12a-4: the explicit waits and fences, in their plain forms (`tcgen05.wait::ld`, `tcgen05.wait::st`,
            // `tcgen05.fence::before_thread_sync` / `after_thread_sync`). NVIDIA only. Runtime UNVERIFIED on hardware, ptxas for `sm_100a` only.
            Stmt::Tcgen05WaitLd => {
                self.tcgen05_used = true;
                self.line("asm volatile(\"tcgen05.wait::ld.sync.aligned;\" ::: \"memory\");");
            }
            Stmt::Tcgen05WaitSt => {
                self.tcgen05_used = true;
                self.line("asm volatile(\"tcgen05.wait::st.sync.aligned;\" ::: \"memory\");");
            }
            Stmt::Tcgen05Fence { after } => {
                self.tcgen05_used = true;
                let which = if *after { "after" } else { "before" };
                self.line(&format!(
                    "asm volatile(\"tcgen05.fence::{which}_thread_sync;\" ::: \"memory\");"
                ));
            }
            // ROADMAP S12a-3: `tcgen05.commit` as the IR spells it: ONE `bar`, an `mbarrier::arrive::one` completion mechanism, no multicast and no
            // `ctaMask` (the multicast form, which names the destination CTAs, is HELD by ROADMAP S12 (b) and is not built). `.cta_group::1` like the
            // allocation statements; the barrier is a `Shared` allocation of 64-bit elements, addressed as a `shared::cluster` address (a CTA's own
            // shared window is part of it). Runtime UNVERIFIED on hardware, ptxas for `sm_100a` only.
            Stmt::Tcgen05Commit { bar } => {
                let addr = self.mbar_addr(bar, "Tcgen05Commit")?;
                self.tcgen05_used = true;
                self.line(&format!(
                    "asm volatile(\"tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\" :: \"r\"({addr}) : \"memory\");"
                ));
            }
            // ROADMAP S12a-5: `tcgen05.mma.cta_group::1.kind::f16`, one thread issues `D = A.B (+ D)`: `K = 16` per instruction, `M = 128`, `N` a
            // multiple of 16 up to 256 (PTX ISA 9.5 Table 50), `A` and `B` from `Shared` through 64-bit matrix descriptors (9.7.18.4.1) and the
            // 32-bit instruction descriptor (9.7.18.4.2, Table 53), `D` in tensor memory at the allocation's address plus `d_col`. Built: K-major
            // `Canonical` operands without swizzle, `F16`/`Bf16` inputs, an `F32` accumulator, `m = 128`. Everything else is refused by name
            // (`M = 64`, a swizzle, MN-major, an `F16` accumulator, mixed `B`): not built, never guessed. Completion is signalled by a later
            // `Tcgen05Commit`. Runtime UNVERIFIED on hardware (no sm_100 device on the lane's box): ptxas for `sm_100a` only.
            Stmt::Tcgen05Mma {
                n,
                ab,
                acc,
                a,
                b,
                d,
                d_col,
                scale_d,
                a_layout,
                b_layout,
                m,
                d_lane,
                b_ty,
                negate_a,
                negate_b,
                disable_output_lane,
                block_scale,
                a_tmem,
                collector_a,
            } => {
                if *disable_output_lane != [0; 4] || block_scale.is_some() {
                    return Err(refuse(format!(
                        "kernel `{}`: `tcgen05.mma` with an output-lane disable vector or the block-scaled form is not lowered by the CUDA backend yet",
                        self.k.name
                    )));
                }
                self.tcgen05_mma(
                    *n,
                    *ab,
                    *acc,
                    a,
                    b,
                    *d,
                    d_col,
                    scale_d,
                    *a_layout,
                    *b_layout,
                    *m,
                    *d_lane,
                    *b_ty,
                    *negate_a,
                    *negate_b,
                    a_tmem.as_ref(),
                    *collector_a,
                )?;
            }
            // ROADMAP S3: the `wgmma` statements, issued by a whole warpgroup (which the kernel arranges).
            Stmt::WgmmaFence => {
                self.wgmma_used = true;
                self.line("asm volatile(\"wgmma.fence.sync.aligned;\" ::: \"memory\");");
            }
            Stmt::WgmmaCommit => {
                self.wgmma_used = true;
                self.line("asm volatile(\"wgmma.commit_group.sync.aligned;\" ::: \"memory\");");
            }
            Stmt::WgmmaWait { pending } => {
                if *pending > 7 {
                    return Err(refuse(format!(
                        "kernel `{}`: `WgmmaWait` with {pending} pending groups: `wgmma.wait_group` takes 0 to 7",
                        self.k.name
                    )));
                }
                self.wgmma_used = true;
                self.line(&format!(
                    "asm volatile(\"wgmma.wait_group.sync.aligned {pending};\" ::: \"memory\");"
                ));
                // Replaced once every `Wgmma` has been seen (a loop's wait can come before its `Wgmma` in the text).
                self.line(WGMMA_REGISTER_BARRIER);
            }
            Stmt::Wgmma {
                n,
                ab,
                acc,
                a,
                b,
                d,
                scale_d,
                a_layout,
                b_layout,
                a_regs,
                b_ty,
                satfinite,
            } => {
                if a_regs.is_some() || b_ty.is_some_and(|t| t != *ab) || *satfinite {
                    return Err(refuse(format!(
                        "kernel `{}`: `Wgmma` with `A` from registers, a `B` type that differs from `A` or `.satfinite` is not lowered by the CUDA backend yet",
                        self.k.name
                    )));
                }
                self.wgmma(*n, *ab, *acc, (a, *a_layout), (b, *b_layout), *d, scale_d)?;
            }
            // `D = A.B + C` over `Private` fragments, one warp: the atoms of `mma_sync`.
            Stmt::Mma {
                atom,
                a,
                b,
                c,
                d,
                extra,
            } => {
                let body = crate::mma_sync::lines(atom, [*a, *b, *c, *d], extra)
                    .ok_or_else(|| {
                        refuse(format!(
                            "kernel `{}`: statement `Mma` with atom `{}` is not lowered by the CUDA backend yet",
                            self.k.name,
                            atom.name()
                        ))
                    })?;
                self.mma_used = true;
                self.line("{");
                self.depth += 1;
                for l in body {
                    self.line(&l);
                }
                self.depth -= 1;
                self.line("}");
            }
            Stmt::AtomicCas {
                place,
                expected,
                desired,
                old,
                order,
                scope,
            } => self.atomic_cas_raw(place, expected, desired, *old, *order, *scope)?,
            Stmt::StorePtr { array, index, from } => {
                self.pointer_decl(*from)?;
                self.line("{");
                self.depth += 1;
                let at = self.ptr_array_at(*array, index)?;
                self.line(&format!("{at} = l{from};"));
                self.depth -= 1;
                self.line("}");
            }
            Stmt::PtrToInt { local, from } => {
                self.pointer_decl(*from)?;
                self.line(&format!(
                    "unsigned long long l{local} = (unsigned long long)(l{from});"
                ));
            }
            Stmt::SetPtr { local, value } => {
                let v = self.ptr_expr(*local, value)?;
                self.line(&format!("l{local} = {v};"));
            }
            other => {
                return Err(refuse(format!(
                    "kernel `{}`: statement `{}` is not lowered by the CUDA backend yet",
                    self.k.name,
                    stmt_name(other)
                )));
            }
        }
        Ok(())
    }

    /// `Call`: one plain call of the callee's one `__device__` definition. Scalars and buffers travel in the callee's argument block (as
    /// for a launched function), a pointer argument as a native `T*` function argument by value. Nothing is cloned or specialised, no space
    /// is spelled, passed or recorded, and no hint is put on the call.
    fn call_fn(
        &mut self,
        callee: u32,
        args: &[CallArg],
        result: Option<u32>,
    ) -> Result<(), LowerError> {
        let name = self.k.name.clone();
        let devs = self.devs;
        let Some(dev) = devs.iter().find(|d| d.callee == callee) else {
            return Err(refuse(format!(
                "kernel `{name}`: statement `Call` is not lowered by the CUDA backend yet outside `Cuda::lower_launch_module` (the callee lives in the module)"
            )));
        };
        if args.len() != dev.kernel.params.len() {
            return Err(refuse(format!(
                "kernel `{name}`: `Call` of `{}` with {} arguments for {} parameters",
                dev.kernel.name,
                args.len(),
                dev.kernel.params.len()
            )));
        }
        let rt = match (result, dev.kernel.result) {
            (Some(l), Some(_)) => Some((l, self.local_ctype(l)?)),
            (None, _) => None,
            (Some(_), None) => {
                return Err(refuse(format!(
                    "kernel `{name}`: `Call` asks `{}` for a result it has none of",
                    dev.kernel.name
                )));
            }
        };
        // The statement declares its result local, in the enclosing scope.
        if let Some((l, t)) = &rt {
            self.line(&format!("{t} l{l};"));
        }
        self.line("{");
        self.depth += 1;
        self.line(&format!("{} _ca;", dev.sname));
        let mut actual = Vec::new();
        for (i, (arg, param)) in args.iter().zip(&dev.kernel.params).enumerate() {
            match (arg, &param.kind) {
                (CallArg::Scalar(e), ParamKind::Scalar { .. }) => {
                    let v = self.ex(e)?;
                    self.line(&format!("_ca.s{i} = {v};"));
                }
                (CallArg::Struct(es), ParamKind::Struct { fields }) if es.len() == fields.len() => {
                    for (j, e) in es.iter().enumerate() {
                        let v = self.ex(e)?;
                        self.line(&format!("_ca.p{i}_f{j} = {v};"));
                    }
                }
                (
                    CallArg::Buffer(j),
                    ParamKind::Buffer {
                        rank: Some(rank), ..
                    },
                ) => {
                    for d in 0..*rank {
                        self.line(&format!("_ca.b{i}_shape[{d}] = a.b{j}_shape[{d}];"));
                        self.line(&format!("_ca.b{i}_stride[{d}] = a.b{j}_stride[{d}];"));
                    }
                    self.line(&format!("_ca.b{i}_base = a.b{j}_base;"));
                    actual.push(format!("p{j}"));
                }
                // The caller's set pointer local, by value: the same written space and pointee (the checker's), never `Generic`.
                (CallArg::Ptr(l), ParamKind::Pointer { .. }) => {
                    self.pointer_decl(*l)?;
                    actual.push(format!("l{l}"));
                }
                _ => {
                    return Err(refuse(format!(
                        "kernel `{name}`: `Call` argument {i} of `{}` is not a scalar, a struct, a global buffer or a pointer",
                        dev.kernel.name
                    )));
                }
            }
        }
        if dev
            .kernel
            .params
            .iter()
            .all(|p| matches!(p.kind, ParamKind::Pointer { .. }))
        {
            self.line("_ca._unused = 0;");
        }
        actual.push("_ca".into());
        let call = format!("{}({})", dev.name, actual.join(", "));
        match rt {
            Some((l, t)) => self.line(&format!("l{l} = ({t})({call});")),
            None => self.line(&format!("{call};")),
        }
        self.depth -= 1;
        self.line("}");
        Ok(())
    }

    /// `LaunchGrid` (ROADMAP U49), see the module docs.
    fn launch_grid(
        &mut self,
        (callee, block): (u32, [u32; 3]),
        grid: &[ScalarExpr; 3],
        stream: LaunchStream,
        args: &[CallArg],
    ) -> Result<(), LowerError> {
        let name = self.k.name.clone();
        let children = self.children;
        let Some(child) = children
            .iter()
            .find(|c| c.callee == callee && c.block == block)
        else {
            return Err(refuse(format!(
                "kernel `{name}`: statement `LaunchGrid` is not lowered by the CUDA backend yet outside `Cuda::lower_launch_module`"
            )));
        };
        let stream = match stream {
            LaunchStream::Null => "",
            LaunchStream::FireAndForget => ", 0, cudaStreamFireAndForget",
            LaunchStream::Tail => ", 0, cudaStreamTailLaunch",
            other => {
                return Err(refuse(format!(
                    "kernel `{name}`: `LaunchGrid` on stream `{other:?}` is not lowered"
                )));
            }
        };
        let extents = [self.ex(&grid[0])?, self.ex(&grid[1])?, self.ex(&grid[2])?];
        self.line("{");
        self.depth += 1;
        for (axis, e) in ["x", "y", "z"].iter().zip(&extents) {
            self.line(&format!("unsigned int _g{axis} = (unsigned int)({e});"));
        }
        self.line("if (_gx == 0u || _gy == 0u || _gz == 0u) __trap();");
        self.line(&format!("{} _ca;", child.sname));
        let mut actual = Vec::new();
        for (i, (arg, param)) in args.iter().zip(&child.kernel.params).enumerate() {
            match (arg, &param.kind) {
                (CallArg::Scalar(e), ParamKind::Scalar { .. }) => {
                    let v = self.ex(e)?;
                    self.line(&format!("_ca.s{i} = {v};"));
                }
                (
                    CallArg::Buffer(j),
                    ParamKind::Buffer {
                        rank: Some(rank), ..
                    },
                ) => {
                    for d in 0..*rank {
                        self.line(&format!("_ca.b{i}_shape[{d}] = a.b{j}_shape[{d}];"));
                        self.line(&format!("_ca.b{i}_stride[{d}] = a.b{j}_stride[{d}];"));
                    }
                    self.line(&format!("_ca.b{i}_base = a.b{j}_base;"));
                    actual.push(format!("p{j}"));
                }
                _ => {
                    return Err(refuse(format!(
                        "kernel `{name}`: `LaunchGrid` argument {i} is not a scalar or a global buffer"
                    )));
                }
            }
        }
        if args.is_empty() {
            self.line("_ca._unused = 0;");
        }
        actual.push("_ca".into());
        let [bx, by, bz] = block;
        self.line(&format!(
            "{}<<<dim3(_gx, _gy, _gz), dim3({bx}, {by}, {bz}){stream}>>>({});",
            child.name,
            actual.join(", ")
        ));
        // A rejected launch (for one, a full pending-launch pool) would otherwise drop the grid silently.
        self.line("if (cudaGetLastError() != cudaSuccess) __trap();");
        self.depth -= 1;
        self.line("}");
        self.launch_used = true;
        Ok(())
    }

    /// `Tcgen05Ld` (ROADMAP S12a-4), see the statement arm.
    fn tmem_load(
        &mut self,
        src: u32,
        col: &ScalarExpr,
        count: u32,
        dst: u32,
    ) -> Result<(), LowerError> {
        let name = self.k.name.clone();
        let (Some(sd), Some(dd)) = (
            self.k.allocs.get(src as usize),
            self.k.allocs.get(dst as usize),
        ) else {
            return Err(refuse(format!(
                "kernel `{name}`: `Tcgen05Ld` names an allocation that is not declared"
            )));
        };
        if !matches!(sd.space, MemorySpace::Tensor) || !matches!(dd.space, MemorySpace::Private) {
            return Err(refuse(format!(
                "kernel `{name}`: `Tcgen05Ld` reads a `Tensor` allocation into a `Private` one, got {:?} into {:?}",
                sd.space, dd.space
            )));
        }
        if !(1..=128).contains(&count) || !count.is_power_of_two() {
            return Err(refuse(format!(
                "kernel `{name}`: `Tcgen05Ld` of {count} columns: a power of two from 1 to 128 is required"
            )));
        }
        if !matches!(dd.extent, Extent::Static(n) if n >= count) || dd.elem != sd.elem {
            return Err(refuse(format!(
                "kernel `{name}`: `Tcgen05Ld` into `{}` ({:?} of {:?}): at least {count} elements of the tensor element type {:?} are required",
                dd.name, dd.extent, dd.elem, sd.elem
            )));
        }
        let to_val = match sd.elem {
            ElementKind::F32 => "__uint_as_float",
            ElementKind::I32 => "(int)",
            _ => "(unsigned int)",
        };
        let c = self.ex(col)?;
        self.tcgen05_used = true;
        self.line("{");
        self.depth += 1;
        self.line(&format!(
            "unsigned int _t = *(volatile unsigned int*)&tm{src};"
        ));
        self.line(
            "unsigned int _w = ((threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.x * blockDim.y) >> 5) & 3u;",
        );
        // Lane `32 * (w % 4)` is `w << 5`, in bits 31:16 of the address: `w << 21`.
        self.line(&format!(
            "unsigned int _a = _t + (_w << 21) + (unsigned int)({c});"
        ));
        self.line(&format!("unsigned int _r[{count}];"));
        let regs: Vec<String> = (0..count).map(|i| format!("%{i}")).collect();
        let outs: Vec<String> = (0..count).map(|i| format!("\"=r\"(_r[{i}])")).collect();
        self.line(&format!(
            "asm volatile(\"tcgen05.ld.sync.aligned.32x32b.x{count}.b32 {{{}}}, [%{count}];\" : {} : \"r\"(_a) : \"memory\");",
            regs.join(", "),
            outs.join(", ")
        ));
        self.line("asm volatile(\"tcgen05.wait::ld.sync.aligned;\" ::: \"memory\");");
        for i in 0..count {
            self.line(&format!("pv{dst}[{i}] = {to_val}(_r[{i}]);"));
        }
        self.depth -= 1;
        self.line("}");
        Ok(())
    }

    /// `Tcgen05Mma` (ROADMAP S12a-5), see the statement arm.
    #[allow(
        clippy::too_many_arguments,
        reason = "one parameter per field of the `Tcgen05Mma` statement the arm destructures"
    )]
    fn tcgen05_mma(
        &mut self,
        n: u32,
        ab: ElementKind,
        acc: ElementKind,
        a: &Place,
        b: &Place,
        d: u32,
        d_col: &ScalarExpr,
        scale_d: &ScalarExpr,
        a_layout: OperandLayout,
        b_layout: OperandLayout,
        m: u32,
        d_lane: u32,
        b_ty: Option<ElementKind>,
        negate_a: bool,
        negate_b: bool,
        a_tmem: Option<&Tcgen05ATmem>,
        collector_a: Option<Tcgen05CollectorOp>,
    ) -> Result<(), LowerError> {
        let name = self.k.name.clone();
        let not_built = |what: String| {
            refuse(format!(
                "kernel `{name}`: `Tcgen05Mma` with {what} is not lowered by the CUDA backend yet (only K-major, unswizzled `Canonical` operands of `F16` or `Bf16`, an `F32` accumulator and `m = 128` are built)"
            ))
        };
        let atype = match ab {
            ElementKind::F16 => 0u32,
            ElementKind::Bf16 => 1u32,
            other => return Err(not_built(format!("input type {other:?}"))),
        };
        if acc != ElementKind::F32 {
            return Err(not_built(format!("accumulator {acc:?}")));
        }
        if m != 128 || d_lane != 0 {
            return Err(not_built(format!("m = {m}, d_lane = {d_lane}")));
        }
        if let Some(t) = b_ty
            && t != ab
        {
            return Err(not_built(format!("a `B` type {t:?} that differs from `A`")));
        }
        if !(16..=256).contains(&n) || !n.is_multiple_of(16) {
            return Err(refuse(format!(
                "kernel `{name}`: `Tcgen05Mma` with n = {n} is not lowered by the CUDA backend yet: a multiple of 16 from 16 to 256 is required for M = 128 (PTX ISA 9.5 Table 50)"
            )));
        }
        match self.k.allocs.get(d as usize) {
            Some(decl) if matches!(decl.space, MemorySpace::Tensor) => {}
            _ => {
                return Err(refuse(format!(
                    "kernel `{name}`: `Tcgen05Mma` names a `D` allocation that is not a declared `Tensor` allocation"
                )));
            }
        }
        let desc_hi = |l: OperandLayout, which: &str| -> Result<u64, LowerError> {
            match l {
                OperandLayout::Canonical {
                    major: Major::K,
                    swizzle: Swizzle::None,
                    lbo: Some(lbo),
                    sbo,
                } => {
                    if !lbo.is_multiple_of(16)
                        || !sbo.is_multiple_of(16)
                        || (lbo >> 4) > 0x3FFF
                        || (sbo >> 4) > 0x3FFF
                    {
                        return Err(refuse(format!(
                            "kernel `{name}`: `Tcgen05Mma` {which} layout: lbo {lbo} and sbo {sbo} must be multiples of 16 bytes below 256 KiB (descriptor fields of 14 bits, in units of 16 bytes)"
                        )));
                    }
                    // bits 16-29 LBO >> 4, bits 32-45 SBO >> 4, bits 46-48 the fixed pattern 0b001, base offset 0, swizzle 0.
                    Ok((u64::from(lbo >> 4) << 16) | (u64::from(sbo >> 4) << 32) | (1u64 << 46))
                }
                other => Err(not_built(format!("the {which} layout {other:?}"))),
            }
        };
        // `A` from tensor memory is read by address, not through a descriptor (its layout is `RowMajor`, which the descriptor cannot read).
        let a_hi = match a_tmem {
            Some(_) => 0,
            None => desc_hi(a_layout, "`A`")?,
        };
        let b_hi = desc_hi(b_layout, "`B`")?;
        let smem_addr = |this: &mut Self, p: &Place, which: &str| -> Result<String, LowerError> {
            let Place::Alloc { alloc, .. } = p else {
                return Err(refuse(format!(
                    "kernel `{name}`: `Tcgen05Mma` needs a `Shared` allocation place for {which}"
                )));
            };
            let decl = &this.k.allocs[*alloc as usize];
            if !matches!(decl.space, MemorySpace::Shared) || decl.elem != ab {
                return Err(refuse(format!(
                    "kernel `{name}`: `Tcgen05Mma` {which} on `{}` ({:?} of {:?}): a `Shared` allocation of {ab:?} is required",
                    decl.name, decl.space, decl.elem
                )));
            }
            let lv = this.place(p)?;
            Ok(format!("(unsigned int)__cvta_generic_to_shared(&{lv})"))
        };
        let a_addr = match a_tmem {
            Some(_) => String::new(),
            None => smem_addr(self, a, "`A`")?,
        };
        let a_tmem_text = match a_tmem {
            Some(t) => {
                match self.k.allocs.get(t.alloc as usize) {
                    Some(decl) if matches!(decl.space, MemorySpace::Tensor) => {}
                    _ => {
                        return Err(refuse(format!(
                            "kernel `{name}`: `Tcgen05Mma` names an `A` allocation in tensor memory that is not a declared `Tensor` allocation"
                        )));
                    }
                }
                if !matches!(a_layout, OperandLayout::RowMajor) {
                    return Err(not_built(format!(
                        "`A` in tensor memory with the layout {a_layout:?}"
                    )));
                }
                let acol = self.ex(&t.col)?;
                Some((t.alloc, acol))
            }
            None => None,
        };
        let b_addr = smem_addr(self, b, "`B`")?;
        // `.collector::a::*` follows the kind; `Discard` is the instruction's default, so `None` and `Some(Discard)` print the same text.
        let collector = match collector_a {
            Some(Tcgen05CollectorOp::Fill) => ".collector::a::fill",
            Some(Tcgen05CollectorOp::Use) => ".collector::a::use",
            Some(Tcgen05CollectorOp::LastUse) => ".collector::a::lastuse",
            Some(Tcgen05CollectorOp::Discard) | None => "",
        };
        // Instruction descriptor (PTX ISA 9.5 Table 53, `.kind::f16`): dtype F32 = 1 at bit 4, atype/btype at 7 and 10 (F16 = 0, BF16 = 1),
        // negate A/B at 13/14, no transpose (K-major), N >> 3 at bit 17, M >> 4 at bit 24, dense, no saturate, K implied (16).
        let idesc: u32 = (1 << 4)
            | (atype << 7)
            | (atype << 10)
            | (u32::from(negate_a) << 13)
            | (u32::from(negate_b) << 14)
            | ((n >> 3) << 17)
            | ((m >> 4) << 24);
        let col = self.ex(d_col)?;
        let sc = self.ex(scale_d)?;
        self.tcgen05_used = true;
        self.line("{");
        self.depth += 1;
        self.line(&format!(
            "unsigned int _t = *(volatile unsigned int*)&tm{d} + (unsigned int)({col});"
        ));
        if let Some((alloc, acol)) = &a_tmem_text {
            self.line(&format!(
                "unsigned int _ta = *(volatile unsigned int*)&tm{alloc} + (unsigned int)({acol});"
            ));
        } else {
            self.line(&format!(
                "unsigned long long _ad = ((unsigned long long)(({a_addr}) >> 4) & 0x3FFFull) | {a_hi}ull;"
            ));
        }
        self.line(&format!(
            "unsigned long long _bd = ((unsigned long long)(({b_addr}) >> 4) & 0x3FFFull) | {b_hi}ull;"
        ));
        self.line(&format!("unsigned int _id = {idesc}u;"));
        if a_tmem_text.is_some() {
            self.line(&format!(
                "asm volatile(\"{{ .reg .pred p; setp.ne.b32 p, %4, 0; tcgen05.mma.cta_group::1.kind::f16{collector} [%0], [%1], %2, %3, p; }}\" :: \"r\"(_t), \"r\"(_ta), \"l\"(_bd), \"r\"(_id), \"r\"((unsigned int)({sc})) : \"memory\");"
            ));
        } else {
            self.line(&format!(
                "asm volatile(\"{{ .reg .pred p; setp.ne.b32 p, %4, 0; tcgen05.mma.cta_group::1.kind::f16{collector} [%0], %1, %2, %3, p; }}\" :: \"r\"(_t), \"l\"(_ad), \"l\"(_bd), \"r\"(_id), \"r\"((unsigned int)({sc})) : \"memory\");"
            ));
        }
        self.depth -= 1;
        self.line("}");
        Ok(())
    }

    /// `Wgmma` (ROADMAP S3): `m64nNk16`, `D = A.B (+ D)` with `D` the thread's `Private` fragment of `n / 2` floats.
    #[allow(
        clippy::too_many_arguments,
        reason = "one parameter per field of the `Wgmma` statement the arm destructures"
    )]
    fn wgmma(
        &mut self,
        n: u32,
        ab: ElementKind,
        acc: ElementKind,
        a: (&Place, OperandLayout),
        b: (&Place, OperandLayout),
        d: u32,
        scale_d: &ScalarExpr,
    ) -> Result<(), LowerError> {
        let name = self.k.name.clone();
        let not_built = |what: String| {
            refuse(format!(
                "kernel `{name}`: `Wgmma` with {what} is not lowered by the CUDA backend yet (only unswizzled `Canonical` operands of `F16` or `Bf16` and an `F32` accumulator are built)"
            ))
        };
        let ty = match ab {
            ElementKind::F16 => "f16",
            ElementKind::Bf16 => "bf16",
            other => return Err(not_built(format!("input type {other:?}"))),
        };
        if acc != ElementKind::F32 {
            return Err(not_built(format!("accumulator {acc:?}")));
        }
        if !(8..=256).contains(&n) || !n.is_multiple_of(8) {
            return Err(refuse(format!(
                "kernel `{name}`: `Wgmma` with n = {n}: a multiple of 8 from 8 to 256 is required"
            )));
        }
        let regs = u64::from(n / 2);
        match self.k.allocs.get(d as usize) {
            Some(decl)
                if matches!(decl.space, MemorySpace::Private)
                    && decl.elem == ElementKind::F32
                    && matches!(decl.extent, Extent::Static(e) if u64::from(e) >= regs) => {}
            _ => {
                return Err(refuse(format!(
                    "kernel `{name}`: `Wgmma` needs a `Private` `F32` allocation of at least {regs} elements for `D`"
                )));
            }
        }
        let operand = |this: &mut Self,
                       (place, layout): (&Place, OperandLayout),
                       which: &str|
         -> Result<(String, u64, u32), LowerError> {
            let OperandLayout::Canonical {
                major,
                swizzle: Swizzle::None,
                lbo: Some(lbo),
                sbo,
            } = layout
            else {
                return Err(not_built(format!("the {which} layout {layout:?}")));
            };
            // 14-bit fields in units of 16 bytes.
            if [lbo, sbo]
                .iter()
                .any(|v| !v.is_multiple_of(16) || (v >> 4) > 0x3FFF)
            {
                return Err(refuse(format!(
                    "kernel `{name}`: `Wgmma` {which} layout: lbo {lbo} and sbo {sbo} must be multiples of 16 bytes below 256 KiB"
                )));
            }
            let Place::Alloc { alloc, .. } = place else {
                return Err(refuse(format!(
                    "kernel `{name}`: `Wgmma` needs a `Shared` allocation place for {which}"
                )));
            };
            let decl = &this.k.allocs[*alloc as usize];
            if !matches!(decl.space, MemorySpace::Shared) || decl.elem != ab {
                return Err(refuse(format!(
                    "kernel `{name}`: `Wgmma` {which} on `{}` ({:?} of {:?}): a `Shared` allocation of {ab:?} is required",
                    decl.name, decl.space, decl.elem
                )));
            }
            let lv = this.place(place)?;
            // bits 0-13 the address >> 4, 16-29 LBO >> 4, 32-45 SBO >> 4; base offset 0 and no swizzle.
            let hi = (u64::from(lbo >> 4) << 16) | (u64::from(sbo >> 4) << 32);
            let trans = u32::from(matches!(major, Major::MN));
            Ok((
                format!("(unsigned int)__cvta_generic_to_shared(&{lv})"),
                hi,
                trans,
            ))
        };
        let (a_addr, a_hi, a_trans) = operand(self, a, "`A`")?;
        let (b_addr, b_hi, b_trans) = operand(self, b, "`B`")?;
        let sc = self.ex(scale_d)?;
        self.wgmma_used = true;
        if !self.wgmma_d.contains(&(d, regs)) {
            self.wgmma_d.push((d, regs));
        }
        let list = (0..regs)
            .map(|i| format!("%{i}"))
            .collect::<Vec<_>>()
            .join(", ");
        let outs = (0..regs)
            .map(|i| format!("\"+f\"(pv{d}[{i}])"))
            .collect::<Vec<_>>()
            .join(", ");
        let (ad, bd, s) = (regs, regs + 1, regs + 2);
        self.line("{");
        self.depth += 1;
        self.line(&format!(
            "unsigned long long _ad = ((unsigned long long)(({a_addr}) >> 4) & 0x3FFFull) | {a_hi}ull;"
        ));
        self.line(&format!(
            "unsigned long long _bd = ((unsigned long long)(({b_addr}) >> 4) & 0x3FFFull) | {b_hi}ull;"
        ));
        self.line(&format!(
            "asm volatile(\"{{ .reg .pred p; setp.ne.b32 p, %{s}, 0; wgmma.mma_async.sync.aligned.m64n{n}k16.f32.{ty}.{ty} {{{list}}}, %{ad}, %{bd}, p, 1, 1, {a_trans}, {b_trans}; }}\" : {outs} : \"l\"(_ad), \"l\"(_bd), \"r\"((unsigned int)({sc})) : \"memory\");"
        ));
        self.depth -= 1;
        self.line("}");
        Ok(())
    }

    /// `cp.async.bulk.tensor.{1d..5d}` from global memory into `Shared` (PTX ISA 9.5 5.5.4; sm_90 or newer). The map's address is
    /// that of its first element in a global buffer. The `.im2col` mode and the `cache_policy` operand are not built.
    fn copy_tensor(
        &mut self,
        dst: &Place,
        map: &Place,
        coords: &[ScalarExpr],
        bar: &Place,
        im2col: bool,
        l2: bool,
    ) -> Result<(), LowerError> {
        let name = self.k.name.clone();
        if im2col || l2 {
            return Err(refuse(format!(
                "kernel `{name}`: `CopyTensor` in the im2col mode or with an L2 eviction priority is not lowered by the CUDA backend yet"
            )));
        }
        let (Place::Alloc { alloc, .. }, Place::Logical { .. }) = (dst, map) else {
            return Err(refuse(format!(
                "kernel `{name}`: `CopyTensor` needs a `Shared` allocation destination and a tensor map in a global buffer"
            )));
        };
        let dims = coords.len();
        if !(1..=5).contains(&dims) {
            return Err(refuse(format!(
                "kernel `{name}`: `CopyTensor` with {dims} coordinates (1 to 5)"
            )));
        }
        let bar_addr = self.mbar_addr(bar, "CopyTensor")?;
        let lv = self.place(dst)?;
        let dst_addr = format!("(unsigned int)__cvta_generic_to_shared(&{lv})");
        let map_lv = self.place(map)?;
        self.line("{");
        self.depth += 1;
        self.tile_coords(coords)?;
        // Operands: %0 the destination, %1 the map, %2.. the coordinates, then the barrier.
        let list = (0..dims)
            .map(|d| format!("%{}", d + 2))
            .collect::<Vec<_>>()
            .join(", ");
        let bar_op = dims + 2;
        let inputs: String = (0..dims).map(|d| format!("\"r\"((int)_c{d}), ")).collect();
        self.line(&format!(
            "asm volatile(\"cp.async.bulk.tensor.{dims}d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {{{list}}}], [%{bar_op}];\" :: \"r\"({dst_addr}), \"l\"(&{map_lv}), {inputs}\"r\"({bar_addr}) : \"memory\");"
        ));
        self.depth -= 1;
        self.line("}");
        self.tile_allocs.push(*alloc);
        self.mbar_used = true;
        self.bulk_used = true;
        self.flagged = true;
        Ok(())
    }

    /// `cp.async.bulk.prefetch.tensor.{1d..5d}.L2.global` (PTX ISA 9.5; sm_90 or newer): one tile brought into L2 through the
    /// map in a global buffer. It has no destination and no completion. The `cache_policy` operand is not built.
    fn prefetch_tensor(
        &mut self,
        map: &Place,
        coords: &[ScalarExpr],
        l2: bool,
    ) -> Result<(), LowerError> {
        let name = self.k.name.clone();
        if l2 {
            return Err(refuse(format!(
                "kernel `{name}`: `PrefetchTensor` with an L2 eviction priority is not lowered by the CUDA backend yet"
            )));
        }
        let Place::Logical { .. } = map else {
            return Err(refuse(format!(
                "kernel `{name}`: `PrefetchTensor` needs a tensor map in a global buffer"
            )));
        };
        let dims = coords.len();
        if !(1..=5).contains(&dims) {
            return Err(refuse(format!(
                "kernel `{name}`: `PrefetchTensor` with {dims} coordinates (1 to 5)"
            )));
        }
        let map_lv = self.place(map)?;
        self.line("{");
        self.depth += 1;
        self.tile_coords(coords)?;
        // Operands: %0 the map, %1.. the coordinates.
        let list = (0..dims)
            .map(|d| format!("%{}", d + 1))
            .collect::<Vec<_>>()
            .join(", ");
        let inputs: String = (0..dims).map(|d| format!(", \"r\"((int)_c{d})")).collect();
        self.line(&format!(
            "asm volatile(\"cp.async.bulk.prefetch.tensor.{dims}d.L2.global [%0, {{{list}}}];\" :: \"l\"(&{map_lv}){inputs} : \"memory\");"
        ));
        self.depth -= 1;
        self.line("}");
        self.bulk_used = true;
        self.flagged = true;
        Ok(())
    }

    /// `sust.b.<dim>.<vector>.<width>.<boundary> [surface, {coordinates}], {values};` (PTX `sust`, the unformatted form; NVIDIA only).
    /// The surface handle is the buffer parameter's 64-bit value; the x coordinate is the IR's element index multiplied by the element
    /// size in bytes (a plain multiply, as `sust.b` takes bytes), the other coordinates and the layer print as given (the layer first
    /// for a layered surface). A boundary mode prints as its PTX suffix. Elements of 16 or 32 bits only; any other element type, rank or count is refused by name.
    fn surface_store(
        &mut self,
        buffer: u32,
        coords: &[ScalarExpr],
        layer: Option<&ScalarExpr>,
        value: &[ScalarExpr],
        boundary: SurfaceBoundary,
    ) -> Result<(), LowerError> {
        let name = self.k.name.clone();
        let ParamKind::Buffer { elem, role, rank } = &self.k.params[buffer as usize].kind else {
            return Err(refuse(format!(
                "kernel `{name}`: `SurfaceStore` needs a buffer parameter"
            )));
        };
        if matches!(role, BufferRole::Read) {
            return Err(refuse(format!(
                "kernel `{name}`: `SurfaceStore` into a read-only buffer"
            )));
        }
        let dims = coords.len() + usize::from(layer.is_some());
        if rank.is_some_and(|r| usize::from(r) != dims) || coords.is_empty() || coords.len() > 3 {
            return Err(refuse(format!(
                "kernel `{name}`: `SurfaceStore` with {} coordinate(s){} does not match the buffer's rank",
                coords.len(),
                if layer.is_some() { " and a layer" } else { "" }
            )));
        }
        if layer.is_some() && coords.len() > 2 {
            return Err(refuse(format!(
                "kernel `{name}`: `SurfaceStore` of a layered three-dimensional surface is not lowered"
            )));
        }
        let vec = match value.len() {
            1 => "",
            2 => ".v2",
            4 => ".v4",
            n => {
                return Err(refuse(format!(
                    "kernel `{name}`: `SurfaceStore` of {n} elements (one, two or four)"
                )));
            }
        };
        let (width, reg): (&str, &str) = match elem {
            ElementKind::F32 | ElementKind::I32 | ElementKind::U32 => ("b32", "r"),
            ElementKind::F16 | ElementKind::Bf16 | ElementKind::I16 | ElementKind::U16 => {
                ("b16", "h")
            }
            other => {
                return Err(refuse(format!(
                    "kernel `{name}`: `SurfaceStore` of {other:?} elements is not lowered (16 and 32 bit elements only)"
                )));
            }
        };
        let bits = |v: &str| match elem {
            ElementKind::F32 => format!("__float_as_uint((float)({v}))"),
            ElementKind::I32 | ElementKind::U32 => format!("(unsigned int)({v})"),
            ElementKind::F16 => format!("__half_as_ushort({v})"),
            ElementKind::Bf16 => format!("__bfloat16_as_ushort({v})"),
            _ => format!("(unsigned short)({v})"),
        };
        let dim = if layer.is_some() {
            format!("a{}d", coords.len())
        } else {
            format!("{}d", coords.len())
        };
        let mode = match boundary {
            SurfaceBoundary::Trap => "trap",
            SurfaceBoundary::Clamp => "clamp",
            SurfaceBoundary::Zero => "zero",
            other => {
                return Err(refuse(format!(
                    "kernel `{name}`: `SurfaceStore` boundary {other:?} is not lowered"
                )));
            }
        };
        // The unformatted store takes its x coordinate in bytes: the IR's element index is multiplied by the element size, and
        // nothing else is computed (the other coordinates and the layer print as given).
        let esize = if width == "b32" { 4 } else { 2 };
        let mut ins = Vec::new();
        if let Some(l) = layer {
            ins.push(format!("\"r\"((int)({}))", self.ex(l)?));
        }
        for (d, c) in coords.iter().enumerate() {
            let v = self.ex(c)?;
            if d == 0 {
                ins.push(format!("\"r\"((int)(({v}) * {esize}))"));
            } else {
                ins.push(format!("\"r\"((int)({v}))"));
            }
        }
        let ncoord = ins.len();
        let mut vals = Vec::new();
        for v in value {
            vals.push(format!("\"{reg}\"({})", bits(&self.ex(v)?)));
        }
        let coord_regs: Vec<String> = (1..=ncoord).map(|i| format!("%{i}")).collect();
        let val_regs: Vec<String> = (ncoord + 1..=ncoord + vals.len())
            .map(|i| format!("%{i}"))
            .collect();
        self.line(&format!(
            "asm volatile(\"sust.b.{dim}{vec}.{width}.{mode} [%0, {{{}}}], {{{}}};\" :: \"l\"((unsigned long long)p{buffer}), {}, {} : \"memory\");",
            coord_regs.join(", "),
            val_regs.join(", "),
            ins.join(", "),
            vals.join(", ")
        ));
        Ok(())
    }

    /// `cp.async.bulk.prefetch.L2.global [addr], size` (PTX ISA 9.5; sm_90 or newer): `elems` consecutive elements of a global buffer
    /// from `src` brought into L2. It names the source and a byte count and nothing else (no destination, no tensor map, no
    /// coordinate), changes no value and completes on nothing. The byte count is a non-zero multiple of 16, refused by name otherwise.
    fn prefetch_bulk(&mut self, src: &Place, elems: u32) -> Result<(), LowerError> {
        let name = self.k.name.clone();
        let Place::Logical { buffer, .. } = src else {
            return Err(refuse(format!(
                "kernel `{name}`: `PrefetchBulk` needs a place of a global buffer for its source"
            )));
        };
        let ParamKind::Buffer { elem, .. } = &self.k.params[*buffer as usize].kind else {
            return Err(refuse(format!(
                "kernel `{name}`: `PrefetchBulk` source is not a buffer parameter"
            )));
        };
        let esize = size_align(*elem).unwrap_or(0);
        let bytes = u64::from(esize) * u64::from(elems);
        if bytes == 0 || bytes % 16 != 0 || bytes > u64::from(u32::MAX) {
            return Err(refuse(format!(
                "kernel `{name}`: `PrefetchBulk` of {elems} x {elem:?} is {bytes} bytes (a non-zero multiple of 16)"
            )));
        }
        self.line("{");
        self.depth += 1;
        let lv = self.place(src)?;
        self.line(&format!(
            "asm volatile(\"cp.async.bulk.prefetch.L2.global [%0], %1;\" :: \"l\"(&{lv}), \"r\"((unsigned int){bytes}u) : \"memory\");"
        ));
        self.depth -= 1;
        self.line("}");
        self.bulk_used = true;
        self.flagged = true;
        Ok(())
    }

    /// `cp.async.bulk.tensor.2d ... .tile::gather4` (PTX ISA 9.5 5.5.3.4): four rows of a 2-D tensor into `Shared`, completing
    /// on an `mbarrier`. The `shared::cta` destination needs sm_100 or newer.
    fn gather_tensor(
        &mut self,
        dst: &Place,
        map: &Place,
        col: &ScalarExpr,
        rows: &[ScalarExpr; 4],
        bar: &Place,
    ) -> Result<(), LowerError> {
        let name = self.k.name.clone();
        let (Place::Alloc { alloc, .. }, Place::Logical { .. }) = (dst, map) else {
            return Err(refuse(format!(
                "kernel `{name}`: `GatherTensor` needs a `Shared` allocation destination and a tensor map in a global buffer"
            )));
        };
        let bar_addr = self.mbar_addr(bar, "GatherTensor")?;
        let lv = self.place(dst)?;
        let dst_addr = format!("(unsigned int)__cvta_generic_to_shared(&{lv})");
        let map_lv = self.place(map)?;
        self.line("{");
        self.depth += 1;
        let inputs = self.row4_coords(col, rows)?;
        // Operands: %0 the destination, %1 the map, %2..%6 the column and rows, %7 the barrier.
        self.line(&format!(
            "asm volatile(\"cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes [%0], [%1, {{%2, %3, %4, %5, %6}}], [%7];\" :: \"r\"({dst_addr}), \"l\"(&{map_lv}), {inputs}, \"r\"({bar_addr}) : \"memory\");"
        ));
        self.depth -= 1;
        self.line("}");
        self.tile_allocs.push(*alloc);
        self.gather_used = true;
        self.mbar_used = true;
        self.bulk_used = true;
        self.flagged = true;
        Ok(())
    }

    /// `cp.async.bulk.tensor.2d ... .tile::scatter4` (PTX ISA 9.5 5.5.3.4; sm_100a): four rows from `Shared` into four rows of a
    /// 2-D tensor, in the thread's open bulk group. PTX has no reducing form.
    fn scatter_tensor(
        &mut self,
        map: &Place,
        col: &ScalarExpr,
        rows: &[ScalarExpr; 4],
        src: &Place,
    ) -> Result<(), LowerError> {
        let name = self.k.name.clone();
        let (Place::Alloc { alloc, .. }, Place::Logical { .. }) = (src, map) else {
            return Err(refuse(format!(
                "kernel `{name}`: `ScatterTensor` needs a `Shared` allocation source and a tensor map in a global buffer"
            )));
        };
        let lv = self.place(src)?;
        let src_addr = format!("(unsigned int)__cvta_generic_to_shared(&{lv})");
        let map_lv = self.place(map)?;
        self.line("{");
        self.depth += 1;
        let inputs = self.row4_coords(col, rows)?;
        // Operands: %0 the map, %1..%5 the column and rows, %6 the source.
        self.line(&format!(
            "asm volatile(\"cp.async.bulk.tensor.2d.global.shared::cta.tile::scatter4.bulk_group [%0, {{%1, %2, %3, %4, %5}}], [%6];\" :: \"l\"(&{map_lv}), {inputs}, \"r\"({src_addr}) : \"memory\");"
        ));
        self.depth -= 1;
        self.line("}");
        self.tile_allocs.push(*alloc);
        self.scatter_used = true;
        self.bulk_used = true;
        self.flagged = true;
        Ok(())
    }

    /// The column and four rows of a gather or scatter as `_c0`..`_c4`, trapping when one is negative or past 32 bits, and the
    /// asm inputs that pass them.
    fn row4_coords(
        &mut self,
        col: &ScalarExpr,
        rows: &[ScalarExpr; 4],
    ) -> Result<String, LowerError> {
        let coords: Vec<ScalarExpr> = std::iter::once(col).chain(rows).cloned().collect();
        self.tile_coords(&coords)?;
        self.line("if ((_c0 | _c1 | _c2 | _c3 | _c4) < 0) __trap();");
        Ok((0..5)
            .map(|d| format!("\"r\"((int)_c{d})"))
            .collect::<Vec<_>>()
            .join(", "))
    }

    /// The address of the tensor map at `map` with its state space and asm constraint: a 64-bit address in a global buffer,
    /// or the 32-bit address of a `Shared` array, which is then declared 128-byte aligned.
    fn tensor_map_addr(
        &mut self,
        map: &Place,
        what: &str,
    ) -> Result<(&'static str, &'static str, String), LowerError> {
        match map {
            Place::Logical { .. } => {
                let lv = self.place(map)?;
                Ok(("global", "l", format!("&{lv}")))
            }
            Place::Alloc { alloc, .. }
                if matches!(self.k.allocs[*alloc as usize].space, MemorySpace::Shared) =>
            {
                let lv = self.place(map)?;
                self.tile_allocs.push(*alloc);
                Ok((
                    "shared::cta",
                    "r",
                    format!("(unsigned int)__cvta_generic_to_shared(&{lv})"),
                ))
            }
            _ => Err(refuse(format!(
                "kernel `{}`: `{what}` needs a tensor map in a global buffer or a `Shared` array",
                self.k.name
            ))),
        }
    }

    /// `tensormap.replace.tile.{field}.{global,shared::cta}.b1024.{b32,b64}` (PTX ISA 9.5 9.7.10.29; sm_90 or newer,
    /// `swizzle_atomicity` sm_100).
    fn tensor_map_replace(
        &mut self,
        map: &Place,
        field: &TensorMapField,
    ) -> Result<(), LowerError> {
        let (space, map_c, map_addr) = self.tensor_map_addr(map, "TensorMapReplace")?;
        // The field's name, its dimension where it takes one, and the new value as (constraint, C expression).
        let (name, ord, constraint, value) = match field {
            TensorMapField::Rank(v) => ("rank", None, "r", self.u32_value(v)?),
            TensorMapField::BoxDim { ord, value } => {
                ("box_dim", Some(*ord), "r", self.u32_value(value)?)
            }
            TensorMapField::GlobalDim { ord, value } => {
                ("global_dim", Some(*ord), "r", self.u32_value(value)?)
            }
            TensorMapField::GlobalStride { ord, value } => {
                let v = self.ex(value)?;
                (
                    "global_stride",
                    Some(*ord),
                    "l",
                    format!("(unsigned long long)({v})"),
                )
            }
            TensorMapField::ElementStride { ord, value } => {
                ("element_stride", Some(*ord), "r", self.u32_value(value)?)
            }
            TensorMapField::GlobalAddress { buffer, offset } => {
                let lv = self.place(&Place::Logical {
                    buffer: *buffer,
                    coords: vec![offset.clone()],
                })?;
                ("global_address", None, "l", format!("&{lv}"))
            }
            TensorMapField::ElemType(v) => ("elemtype", None, "n", v.to_string()),
            TensorMapField::InterleaveLayout(v) => ("interleave_layout", None, "n", v.to_string()),
            TensorMapField::SwizzleMode(v) => ("swizzle_mode", None, "n", v.to_string()),
            TensorMapField::SwizzleAtomicity(v) => ("swizzle_atomicity", None, "n", v.to_string()),
            TensorMapField::FillMode(v) => ("fill_mode", None, "n", v.to_string()),
        };
        let ord = ord.map_or(String::new(), |d| format!(" {d},"));
        self.atomicity_used |= matches!(field, TensorMapField::SwizzleAtomicity(_));
        let width = if constraint == "l" { "b64" } else { "b32" };
        self.line(&format!(
            "asm volatile(\"tensormap.replace.tile.{name}.{space}.b1024.{width} [%0],{ord} %1;\" :: \"{map_c}\"({map_addr}), \"{constraint}\"({value}) : \"memory\");"
        ));
        self.bulk_used = true;
        self.flagged = true;
        Ok(())
    }

    fn u32_value(&mut self, v: &ScalarExpr) -> Result<String, LowerError> {
        let v = self.ex(v)?;
        Ok(format!("(unsigned int)({v})"))
    }

    /// `fence.proxy.tensormap::generic.{release,acquire}.{scope}` (PTX ISA 9.5 9.7.15.4; sm_90 or newer).
    fn tensor_map_fence(
        &mut self,
        scope: Scope,
        acquire: Option<&Place>,
    ) -> Result<(), LowerError> {
        let scope = self.proxy_scope(scope, "TensorMapFence")?;
        match acquire {
            None => self.line(&format!(
                "asm volatile(\"fence.proxy.tensormap::generic.release.{scope};\" ::: \"memory\");"
            )),
            Some(map) => {
                let lv = self.place(map)?;
                self.line(&format!(
                    "asm volatile(\"fence.proxy.tensormap::generic.acquire.{scope} [%0], 128;\" :: \"l\"(&{lv}) : \"memory\");"
                ));
            }
        }
        self.bulk_used = true;
        self.flagged = true;
        Ok(())
    }

    /// `tensormap.cp_fenceproxy.global.shared::cta.tensormap::generic.release.{scope}.sync.aligned` (PTX ISA 9.5 9.7.15;
    /// sm_90 or newer): the 128 bytes of a map built in `Shared`, copied out and released.
    fn tensor_map_copy_fence(
        &mut self,
        dst: &Place,
        src: &Place,
        scope: Scope,
    ) -> Result<(), LowerError> {
        let scope = self.proxy_scope(scope, "TensorMapCopyFence")?;
        let (Place::Logical { .. }, Place::Alloc { .. }) = (dst, src) else {
            return Err(refuse(format!(
                "kernel `{}`: `TensorMapCopyFence` needs a `Shared` source map and a global destination",
                self.k.name
            )));
        };
        let (_, _, src_addr) = self.tensor_map_addr(src, "TensorMapCopyFence")?;
        let lv = self.place(dst)?;
        self.line(&format!(
            "asm volatile(\"tensormap.cp_fenceproxy.global.shared::cta.tensormap::generic.release.{scope}.sync.aligned [%0], [%1], 128;\" :: \"l\"(&{lv}), \"r\"({src_addr}) : \"memory\");"
        ));
        self.bulk_used = true;
        self.flagged = true;
        Ok(())
    }

    /// The PTX spelling of a proxy fence's scope.
    fn proxy_scope(&self, scope: Scope, what: &str) -> Result<&'static str, LowerError> {
        match scope {
            Scope::Block => Ok("cta"),
            Scope::Cluster => Ok("cluster"),
            Scope::Device => Ok("gpu"),
            Scope::System => Ok("sys"),
            other => Err(refuse(format!(
                "kernel `{}`: `{what}` with scope {other:?} is not lowered by the CUDA backend yet",
                self.k.name
            ))),
        }
    }

    /// `cp.async.bulk.tensor` from `Shared` to global memory, or `cp.reduce.async.bulk.tensor` when the statement reduces, both
    /// completing in the thread's open bulk group (PTX ISA 9.5 5.5.4; sm_90 or newer). A float `Min` or `Max` is refused: the IR's
    /// rule propagates NaN and the hardware reduction is not shown to.
    fn copy_tensor_store(
        &mut self,
        dst: u32,
        map: &Place,
        coords: &[ScalarExpr],
        src: &Place,
        reduce: Option<AtomicOp>,
        unbuilt: bool,
    ) -> Result<(), LowerError> {
        let name = self.k.name.clone();
        if unbuilt {
            return Err(refuse(format!(
                "kernel `{name}`: `CopyTensorStore` in the im2col mode or with an L2 eviction priority is not lowered by the CUDA backend yet"
            )));
        }
        let (Place::Alloc { alloc, .. }, Place::Logical { .. }) = (src, map) else {
            return Err(refuse(format!(
                "kernel `{name}`: `CopyTensorStore` needs a `Shared` allocation source and a tensor map in a global buffer"
            )));
        };
        let dims = coords.len();
        if !(1..=5).contains(&dims) {
            return Err(refuse(format!(
                "kernel `{name}`: `CopyTensorStore` with {dims} coordinates (1 to 5)"
            )));
        }
        let float = !matches!(
            &self.k.params[dst as usize].kind,
            ParamKind::Buffer { elem, .. } if matches!(
                elem,
                ElementKind::I32 | ElementKind::U32 | ElementKind::I64 | ElementKind::U64
            )
        );
        let op = match reduce {
            None => None,
            Some(AtomicOp::Add) => Some("add"),
            Some(AtomicOp::Min) if !float => Some("min"),
            Some(AtomicOp::Max) if !float => Some("max"),
            Some(AtomicOp::And) => Some("and"),
            Some(AtomicOp::Or) => Some("or"),
            Some(AtomicOp::Xor) => Some("xor"),
            Some(AtomicOp::Inc) => Some("inc"),
            Some(AtomicOp::Dec) => Some("dec"),
            Some(other) => {
                return Err(refuse(format!(
                    "kernel `{name}`: `CopyTensorStore` reducing with {other:?} on this element type is not lowered by the CUDA backend yet"
                )));
            }
        };
        let lv = self.place(src)?;
        let src_addr = format!("(unsigned int)__cvta_generic_to_shared(&{lv})");
        let map_lv = self.place(map)?;
        self.line("{");
        self.depth += 1;
        self.tile_coords(coords)?;
        // Operands: %0 the map, %1.. the coordinates, then the source.
        let list = (0..dims)
            .map(|d| format!("%{}", d + 1))
            .collect::<Vec<_>>()
            .join(", ");
        let src_op = dims + 1;
        let inputs: String = (0..dims).map(|d| format!("\"r\"((int)_c{d}), ")).collect();
        let (head, red) = match op {
            None => ("cp.async.bulk.tensor", String::new()),
            Some(op) => ("cp.reduce.async.bulk.tensor", format!(".{op}")),
        };
        self.line(&format!(
            "asm volatile(\"{head}.{dims}d.global.shared::cta{red}.bulk_group [%0, {{{list}}}], [%{src_op}];\" :: \"l\"(&{map_lv}), {inputs}\"r\"({src_addr}) : \"memory\");"
        ));
        self.depth -= 1;
        self.line("}");
        self.tile_allocs.push(*alloc);
        self.bulk_used = true;
        self.flagged = true;
        Ok(())
    }

    /// The tile coordinates of a tensor-map copy as `_c<d>`, each trapping outside the 32-bit signed range the instruction takes.
    fn tile_coords(&mut self, coords: &[ScalarExpr]) -> Result<(), LowerError> {
        for (d, c) in coords.iter().enumerate() {
            let v = self.ex(c)?;
            self.line(&format!("long long _c{d} = (long long)({v});"));
            self.line(&format!(
                "if (_c{d} < -2147483648ll || _c{d} > 2147483647ll) __trap();"
            ));
        }
        Ok(())
    }

    /// Decline `MbarArriveDrop` on `bar` by name when that barrier also counts a copy's completion: any statement that adds a
    /// transaction count, completes one, commits a tensor-core operation to it or is a copy that signals on it, naming the same
    /// allocation, or one whose barrier is not a plain allocation place (it could be the same object).
    fn refuse_drop_on_counting_barrier(&self, bar: &Place) -> Result<(), LowerError> {
        let Place::Alloc { alloc: dropped, .. } = bar else {
            return Ok(());
        };
        let mut shared = false;
        walk_stmts(&self.k.body, &mut |s| {
            let counted = match s {
                Stmt::MbarArrive { bar, tx: Some(_) }
                | Stmt::MbarCompleteTx { bar, .. }
                | Stmt::MbarExpectTx { bar, .. }
                | Stmt::Tcgen05Commit { bar, .. }
                | Stmt::Tcgen05CommitMulticast { bar, .. }
                | Stmt::CopyBulk { bar, .. }
                | Stmt::CopyBulkMulticast { bar, .. }
                | Stmt::CopyUnpack { bar, .. }
                | Stmt::CopyTensor { bar, .. }
                | Stmt::GatherTensor { bar, .. }
                | Stmt::CopyBulkCluster { bar, .. }
                | Stmt::StoreAsyncCluster { bar, .. }
                | Stmt::AsyncCopyArrive { bar, .. } => Some(bar),
                _ => None,
            };
            match counted {
                Some(Place::Alloc { alloc, .. }) if alloc == dropped => shared = true,
                Some(Place::Alloc { .. }) | None => {}
                Some(_) => shared = true,
            }
        });
        if shared {
            return Err(refuse(format!(
                "kernel `{}`: `MbarArriveDrop` on a barrier that also counts a copy's completion (a transaction count, a copy or a commit signals on it): not lowered by the CUDA backend",
                self.k.name
            )));
        }
        Ok(())
    }

    /// The shared-memory address of the `mbarrier` object at `bar`: a place of a `Shared` allocation of 64-bit elements.
    fn mbar_addr(&mut self, bar: &Place, what: &str) -> Result<String, LowerError> {
        let name = self.k.name.clone();
        let Place::Alloc { alloc, .. } = bar else {
            return Err(refuse(format!(
                "kernel `{name}`: `{what}` needs a `Shared` allocation place for its barrier"
            )));
        };
        let decl = &self.k.allocs[*alloc as usize];
        if !matches!(decl.space, MemorySpace::Shared)
            || !matches!(decl.elem, ElementKind::I64 | ElementKind::U64)
        {
            return Err(refuse(format!(
                "kernel `{name}`: `{what}` on `{}` ({:?} of {:?}): the barrier must be a `Shared` allocation of 64-bit elements (`U64` or `I64`)",
                decl.name, decl.space, decl.elem
            )));
        }
        let lv = self.place(bar)?;
        Ok(format!("(unsigned int)__cvta_generic_to_shared(&{lv})"))
    }

    /// The backstop for a tensor-memory allocation statement: `d` names a declared `Tensor` allocation, `ncols` is a power of two in
    /// 32..=512 (PTX ISA 9.5 9.7.18.7.1: the unit is 32 columns and, without `.exclusive`, a power of two) and the allocation holds
    /// `128 * ncols` elements. The checker enforces the same; this refuses by name if a caller skipped it.
    fn tmem_columns(&self, d: u32, ncols: u32, what: &str) -> Result<(), LowerError> {
        let name = &self.k.name;
        let Some(decl) = self.k.allocs.get(d as usize) else {
            return Err(refuse(format!(
                "kernel `{name}`: `{what}` names allocation {d}, which is not declared"
            )));
        };
        if !matches!(decl.space, MemorySpace::Tensor) {
            return Err(refuse(format!(
                "kernel `{name}`: `{what}` on `{}` ({:?}): not a `Tensor` allocation",
                decl.name, decl.space
            )));
        }
        if !(32..=512).contains(&ncols) || !ncols.is_power_of_two() {
            return Err(refuse(format!(
                "kernel `{name}`: `{what}` of {ncols} columns: a power of two from 32 to 512 is required"
            )));
        }
        if !matches!(decl.extent, Extent::Static(n) if u64::from(n) == 128 * u64::from(ncols)) {
            return Err(refuse(format!(
                "kernel `{name}`: `{what}` of {ncols} columns on `{}`: the allocation must hold exactly 128 * {ncols} elements, has {:?}",
                decl.name, decl.extent
            )));
        }
        Ok(())
    }
}

/// Stands for the `D`-register barrier after a `WgmmaWait` until the kernel's `Wgmma` statements are all known.
const WGMMA_REGISTER_BARRIER: &str = "// wgmma register barrier";

/// The C type of an allocation's element: the typed table, plus `U64` (an `mbarrier` object is a 64-bit word, and the published
/// `unpopped::fixtures` declare it `U64`; it is spelled only for allocations, never loaded or stored as a value).
/// Call `f` on every statement of `b`, inside branches and loops too.
fn walk_stmts(b: &Block, f: &mut dyn FnMut(&Stmt)) {
    for s in &b.0 {
        f(s);
        match s {
            Stmt::If { then, els, .. } => {
                walk_stmts(then, f);
                walk_stmts(els, f);
            }
            Stmt::For { body, .. } | Stmt::While { body, .. } => walk_stmts(body, f),
            _ => {}
        }
    }
}

/// The locals a `PtrToInt` declares: each holds a real address in a `U64`, which is only moved (to `FromInt`), never computed on.
fn address_locals(k: &KernelFn) -> Vec<bool> {
    let mut v = vec![false; k.locals.len()];
    walk_stmts(&k.body, &mut |s| {
        if let Stmt::PtrToInt { local, .. } = s {
            v[*local as usize] = true;
        }
    });
    v
}

/// Which pointer locals name read-only memory: one set from a `Read` buffer, or from a local that is (a `Select` is read-only if
/// either arm is, so the C type admits both). Settled by iterating, as a local can be set from one set later in the body.
fn pointer_constness(k: &KernelFn) -> Vec<bool> {
    let mut c = vec![false; k.locals.len()];
    loop {
        let before = c.clone();
        walk_stmts(&k.body, &mut |s| {
            if let Stmt::StorePtr { array, from, .. } = s
                && c[*from as usize]
            {
                c[*array as usize] = true;
            }
            if let Stmt::SetPtr { local, value } = s {
                let ro = match value {
                    PtrExpr::Base {
                        base: PtrBase::Buffer(b),
                        ..
                    } => matches!(
                        k.params.get(*b as usize).map(|p| &p.kind),
                        Some(ParamKind::Buffer {
                            role: BufferRole::Read,
                            ..
                        })
                    ),
                    PtrExpr::Element { array, .. } => c[*array as usize],
                    PtrExpr::Offset { from, .. } => c[*from as usize],
                    PtrExpr::Select { then, els, .. } => c[*then as usize] || c[*els as usize],
                    _ => false,
                };
                if ro {
                    c[*local as usize] = true;
                }
            }
        });
        if c == before {
            return c;
        }
    }
}

/// The C type of pointer local `i`: `T*`, or `const T*` when `constness` says it can name read-only memory.
fn pointer_ctype(k: &KernelFn, i: u32, constness: &[bool]) -> Result<String, LowerError> {
    let d = &k.locals[i as usize];
    if d.lanes != 1 {
        return Err(refuse(format!(
            "kernel `{}`: pointer local {i} is a packed pointer: not lowered by the CUDA backend yet",
            k.name
        )));
    }
    if !matches!(
        d.pointer,
        Some(
            MemorySpace::Global
                | MemorySpace::Shared
                | MemorySpace::Private
                | MemorySpace::ClusterShared
        )
    ) {
        return Err(refuse(format!(
            "kernel `{}`: pointer local {i} in space {:?} is not lowered by the CUDA backend yet (a written Global, Shared or Private space only)",
            k.name, d.pointer
        )));
    }
    let t = alloc_ctype(d.elem).ok_or_else(|| {
        refuse(format!(
            "kernel `{}`: no CUDA spelling for the pointee of local {i}",
            k.name
        ))
    })?;
    let q = if constness[i as usize] { "const " } else { "" };
    Ok(format!("{q}{t}*"))
}

fn alloc_ctype(elem: ElementKind) -> Option<String> {
    match elem {
        ElementKind::U64 => Some("unsigned long long".to_string()),
        other => type_name(other),
    }
}
/// The CUDA spelling of a float `Unary` whose result is fixed bit for bit (ROADMAP S7): the sign-bit operations, the
/// correctly rounded square root and the roundings to an integer (`Round` is ties-to-even, `rint`). Every other
/// operator, and every integer operand, is declined by node name.
fn float_unary(op: UnaryOp, t: ElementKind) -> Option<&'static str> {
    let (single, double) = match op {
        UnaryOp::Neg => ("-", "-"),
        UnaryOp::Abs => ("fabsf", "fabs"),
        UnaryOp::Sqrt => ("sqrtf", "sqrt"),
        UnaryOp::Floor => ("floorf", "floor"),
        UnaryOp::Ceil => ("ceilf", "ceil"),
        UnaryOp::Trunc => ("truncf", "trunc"),
        UnaryOp::Round => ("rintf", "rint"),
        _ => return None,
    };
    match t {
        ElementKind::F32 => Some(single),
        ElementKind::F64 => Some(double),
        _ => None,
    }
}

/// An integer literal of type `t`, exactly.
fn const_int(v: i128, t: ElementKind, name: &str) -> Result<String, LowerError> {
    let bad = || {
        refuse(format!(
            "kernel `{name}`: constant {v} of type {t:?} is not lowered"
        ))
    };
    Ok(match t {
        ElementKind::I32 => {
            let x = i32::try_from(v).map_err(|_| bad())?;
            if x == i32::MIN {
                "(-2147483647 - 1)".to_string()
            } else {
                format!("{x}")
            }
        }
        ElementKind::U32 => format!("{}u", u32::try_from(v).map_err(|_| bad())?),
        ElementKind::I64 => {
            let v = i64::try_from(v).map_err(|_| bad())?;
            if v == i64::MIN {
                "(-9223372036854775807LL - 1LL)".to_string()
            } else {
                format!("{v}LL")
            }
        }
        _ => return Err(bad()),
    })
}

fn exec_id(id: ExecId, name: &str) -> Result<String, LowerError> {
    let ax = |a: u8| ["x", "y", "z"][usize::from(a.min(2))];
    Ok(match id {
        ExecId::ThreadIdx(a) => format!("threadIdx.{}", ax(a)),
        ExecId::BlockIdx(a) => format!("blockIdx.{}", ax(a)),
        ExecId::BlockDim(a) => format!("blockDim.{}", ax(a)),
        ExecId::GridDim(a) => format!("gridDim.{}", ax(a)),
        other => {
            return Err(refuse(format!(
                "kernel `{name}`: execution id `{}` is not lowered yet",
                variant_name(&format!("{other:?}"))
            )));
        }
    })
}

/// A 16-bit float element type, which a `Shared` allocation may hold as a `Tcgen05Mma` operand tile (see the declaration).
fn is_half_tile(e: ElementKind) -> bool {
    matches!(e, ElementKind::F16 | ElementKind::Bf16)
}

/// Lower `k` to a CUDA `__global__` function, or say why not. See the module docs for the contract.
pub(crate) fn lower_kernel(k: &KernelFn) -> Result<GeneratedKernel, LowerError> {
    check_kernel(k).map_err(|e| refuse(format!("kernel `{}` is ill-formed: {e:?}", k.name)))?;
    let l = lower_checked(k, &[], &[], false)?;
    let mut src = String::new();
    src.push_str("// Generated by baracuda-cuda-emit (kernel-layer lowering), do not edit.\n");
    src.push_str(&format!("// kernel: {}\n", k.name));
    src.push_str(half_includes(&[&l.signature, &l.body]));
    src.push_str(&l.types);
    src.push_str(&l.notes);
    src.push_str(&format!("{} {{\n{}}}\n", l.signature, l.body));
    Ok(GeneratedKernel::new(l.name, src).with_interface(l.interface))
}

/// The name a called function's `__device__` definition and argument block take.
fn fn_symbols(ident_name: &str) -> (String, String) {
    (
        format!("baracuda_cuda_fn_{ident_name}"),
        format!("Args_fn_{ident_name}"),
    )
}

/// The name a function's `__global__` and argument block take.
fn symbols(ident_name: &str) -> (String, String) {
    (
        format!("baracuda_cuda_kernel_{ident_name}"),
        format!("Args_{ident_name}"),
    )
}

/// Lower the `entry` function of `m` together with every grid it launches (ROADMAP U49), and every function it reaches with `Call`, each as one plain `__device__` function.
pub(crate) fn lower_launch_module(m: &Module, entry: u32) -> Result<GeneratedKernel, LowerError> {
    check_module(m, entry).map_err(|e| refuse(format!("module is ill-formed: {e:?}")))?;
    let root = &m.fns[entry as usize];

    // Every (callee, block) reachable from the entry through `LaunchGrid`.
    let mut shapes: Vec<(u32, [u32; 3])> = Vec::new();
    collect_launches(&root.body, &mut shapes);
    let mut next = 0;
    while next < shapes.len() {
        let callee = shapes[next].0;
        collect_launches(&m.fns[callee as usize].body, &mut shapes);
        next += 1;
    }

    let mut children = Vec::with_capacity(shapes.len());
    let mut taken = vec![symbols(&ident(&root.name)).0];
    for &(callee, block) in &shapes {
        let mut kernel = m.fns[callee as usize].clone();
        if kernel.max_depth.is_some() {
            return Err(refuse(format!(
                "kernel `{}`: a launched function with a `max_depth` (bounded recursion) is not lowered by the CUDA backend yet",
                kernel.name
            )));
        }
        // A device-side launch passes no dynamic shared size.
        if kernel
            .allocs
            .iter()
            .any(|a| matches!(a.extent, Extent::Param(_)))
        {
            return Err(refuse(format!(
                "kernel `{}`: a launched function with a dynamic allocation is not lowered by the CUDA backend yet",
                kernel.name
            )));
        }
        kernel.launch = Some(LaunchShape::new(block, [1, 1, 1]));
        let mut id = ident(&kernel.name);
        if shapes.iter().filter(|s| s.0 == callee).count() > 1 {
            let [x, y, z] = block;
            id = format!("{id}_b{x}x{y}x{z}");
        }
        let (name, sname) = symbols(&id);
        if taken.contains(&name) {
            return Err(refuse(format!(
                "module: two launched functions would both be named `{name}`"
            )));
        }
        taken.push(name.clone());
        // The symbol of the emitted function follows the function's name.
        kernel.name = id;
        children.push(Child {
            callee,
            block,
            name,
            sname,
            kernel,
        });
    }

    // Every function reached by `Call` from the entry, a launched function or another called function, each emitted once.
    let mut called: Vec<u32> = Vec::new();
    collect_calls(&root.body, &mut called);
    for c in &children {
        collect_calls(&c.kernel.body, &mut called);
    }
    let mut next = 0;
    while next < called.len() {
        let callee = called[next];
        let Some(f) = m.fns.get(callee as usize) else {
            return Err(refuse(format!(
                "module: a call names function {callee}, which does not exist"
            )));
        };
        collect_calls(&f.body, &mut called);
        next += 1;
    }
    let mut devs = Vec::with_capacity(called.len());
    for &callee in &called {
        let mut kernel = m.fns[callee as usize].clone();
        let id = ident(&kernel.name);
        let (name, sname) = fn_symbols(&id);
        if devs.iter().any(|d: &Dev| d.name == name) {
            return Err(refuse(format!(
                "module: two called functions would both be named `{name}`"
            )));
        }
        kernel.name = id;
        devs.push(Dev {
            callee,
            name,
            sname,
            kernel,
        });
    }

    let top = lower_checked(root, &children, &devs, false)?;
    let lowered_devs = devs
        .iter()
        .map(|d| lower_checked(&d.kernel, &children, &devs, true))
        .collect::<Result<Vec<_>, _>>()?;
    let lowered = children
        .iter()
        .map(|c| lower_checked(&c.kernel, &children, &devs, false))
        .collect::<Result<Vec<_>, _>>()?;

    let mut src = String::new();
    src.push_str("// Generated by baracuda-cuda-emit (kernel-layer lowering), do not edit.\n");
    src.push_str(&format!("// kernel: {}\n", root.name));
    let texts: Vec<&str> = lowered_devs
        .iter()
        .chain(&lowered)
        .chain([&top])
        .flat_map(|l| [l.signature.as_str(), l.body.as_str()])
        .collect();
    src.push_str(half_includes(&texts));
    for l in lowered_devs.iter().chain(&lowered).chain([&top]) {
        src.push_str(&l.types);
    }
    let mut notes: Vec<&str> = Vec::new();
    for l in lowered_devs.iter().chain(&lowered).chain([&top]) {
        for n in l.notes.split_inclusive("#endif\n") {
            if !n.is_empty() && !notes.contains(&n) {
                notes.push(n);
            }
        }
    }
    src.extend(notes);
    for l in lowered_devs.iter().chain(&lowered) {
        src.push_str(&format!("{};\n", l.signature));
    }
    for l in lowered_devs.iter().chain(&lowered).chain([&top]) {
        src.push_str(&format!("{} {{\n{}}}\n", l.signature, l.body));
    }
    let mut interface = top.interface;
    for l in lowered_devs.iter().chain(&lowered) {
        for r in &l.interface.requires {
            if !interface.requires.contains(r) {
                interface = interface.with_requires(r.clone());
            }
        }
    }
    Ok(GeneratedKernel::new(top.name, src).with_interface(interface))
}

/// Every function a body calls with `Stmt::Call`, each once, in source order.
fn collect_calls(b: &Block, out: &mut Vec<u32>) {
    for st in &b.0 {
        match st {
            Stmt::Call { callee, .. } | Stmt::CallTuple { callee, .. } => {
                if !out.contains(callee) {
                    out.push(*callee);
                }
            }
            Stmt::If { then, els, .. } => {
                collect_calls(then, out);
                collect_calls(els, out);
            }
            Stmt::For { body, .. } | Stmt::While { body, .. } => collect_calls(body, out),
            _ => {}
        }
    }
}

/// Every `(callee, block)` a body launches, each once, in source order.
fn collect_launches(b: &Block, out: &mut Vec<(u32, [u32; 3])>) {
    for st in &b.0 {
        match st {
            Stmt::LaunchGrid { callee, block, .. } => {
                if !out.contains(&(*callee, *block)) {
                    out.push((*callee, *block));
                }
            }
            Stmt::If { then, els, .. } => {
                collect_launches(then, out);
                collect_launches(els, out);
            }
            Stmt::For { body, .. } | Stmt::While { body, .. } => collect_launches(body, out),
            _ => {}
        }
    }
}

/// One function's pieces, before they are put together into a source.
struct Lowered {
    name: String,
    /// The argument block struct and its layout assertion.
    types: String,
    /// `#error` guards and target notes.
    notes: String,
    signature: String,
    body: String,
    interface: KernelInterface,
}

fn lower_checked(
    k: &KernelFn,
    children: &[Child],
    devs: &[Dev],
    device_fn: bool,
) -> Result<Lowered, LowerError> {
    if !k.results.is_empty() || (k.result.is_some() && !device_fn) {
        return Err(refuse(format!(
            "kernel `{}`: a callee with a result local is lowered only as a called function of a module (`Cuda::lower_launch_module`), and not with several results",
            k.name
        )));
    }
    if device_fn
        && (k.launch.is_some()
            || !k.allocs.is_empty()
            || !k.shared_pointer_arrays.is_empty()
            || k.max_depth.is_some())
    {
        return Err(refuse(format!(
            "kernel `{}`: a called function with a launch shape, an allocation, a shared pointer array or a recursion bound is not lowered by the CUDA backend yet",
            k.name
        )));
    }
    // The kernel's compute type with no CUDA spelling (the wide integers, `F128`, ...) is refused by name before anything is emitted.
    if value_ctype(k.compute).is_none() {
        return Err(refuse(format!(
            "kernel `{}`: compute type {:?} has no CUDA spelling",
            k.name, k.compute
        )));
    }
    let addresses = address_locals(k);
    for (i, d) in k.locals.iter().enumerate() {
        if d.lanes != 1 {
            return Err(refuse(format!(
                "kernel `{}`: local {i} is packed ({} lanes)",
                k.name, d.lanes
            )));
        }
        // A local of an element type the emitter does not compute (the wide integers `I128`/`U128`/`I256`/`U256` the 0.62 checker admits:
        // their carry-flag lowering is held, ROADMAP S14) is refused HERE, by name, even when nothing reads it.
        if !held(d.elem) && !is_nibble(d.elem) && !(d.elem == ElementKind::U64 && addresses[i]) {
            return Err(refuse(format!(
                "kernel `{}`: local {i} of element type {:?} is not lowered (no CUDA spelling; stage 2 computes in f32, f64, i32, u32 and i64)",
                k.name, d.elem
            )));
        }
    }
    let mut bounds = None;
    let mut cluster = None;
    if let Some(l) = &k.launch {
        if l.devices != 1 {
            return Err(refuse(format!(
                "kernel `{}`: a multi-device launch is not lowered yet (stage 2 lowers a block and a grid)",
                k.name
            )));
        }
        // A thread block cluster is stated at compile time (`__cluster_dims__`, sm_90 or newer): a grid of whole clusters, at most the
        // portable 8 blocks. A fallback cluster shape and a dependent launch are not lowered.
        if let Some(c) = l.cluster {
            let blocks: u64 = c.iter().map(|d| u64::from(*d)).product();
            if l.fallback_cluster.is_some() || l.dependent_launch {
                return Err(refuse(format!(
                    "kernel `{}`: a cluster launch with a fallback cluster shape or a dependent launch is not lowered",
                    k.name
                )));
            }
            if !(1..=8).contains(&blocks)
                || c.iter().zip(l.grid).any(|(d, g)| *d == 0 || g % d != 0)
            {
                return Err(refuse(format!(
                    "kernel `{}`: a cluster of {c:?} blocks on a grid of {:?} is not lowered (1 to 8 blocks, the grid whole clusters)",
                    k.name, l.grid
                )));
            }
            cluster = Some(c);
        }
        // ROADMAP S12a-4: a subgroup launch is lowered when the requested range contains 32, the size of an NVIDIA warp, and the block is
        // whole warps (the subgroup is the warp: the collectives and `Tcgen05Ld` already assume it).
        if let Some(sg) = l.subgroup {
            let block: u64 = l.block.iter().map(|b| u64::from(*b)).product();
            if !(sg.min..=sg.max).contains(&32) || !block.is_multiple_of(32) {
                return Err(refuse(format!(
                    "kernel `{}`: a subgroup launch of {}..={} lanes on a block of {block} threads is not lowered (an NVIDIA subgroup is a warp of 32, and the block must be whole warps)",
                    k.name, sg.min, sg.max
                )));
            }
        }
        let threads = l.block.iter().try_fold(1u32, |a, b| a.checked_mul(*b));
        bounds = threads.filter(|t| (1..=1024).contains(t));
        if bounds.is_none() {
            return Err(refuse(format!(
                "kernel `{}`: block {:?} is not 1..=1024 threads",
                k.name, l.block
            )));
        }
    }
    for a in &k.allocs {
        match (a.space, a.extent) {
            (MemorySpace::Shared, Extent::Static(_)) => {
                if alloc_ctype(a.elem).is_none() && !is_half_tile(a.elem) {
                    return Err(refuse(format!(
                        "kernel `{}`: allocation `{}` of element type {:?} has no CUDA spelling",
                        k.name, a.name, a.elem
                    )));
                }
            }
            // Shared memory sized at launch (`Extent::Param`) is `extern __shared__`: one region, so one such allocation per kernel. The
            // launcher passes `count * element size` as the dynamic shared bytes ([`KernelInterface::dynamic_shared`] names the parameter);
            // the bounds check trusts that count.
            (MemorySpace::Shared, Extent::Param(_)) => {
                if alloc_ctype(a.elem).is_none() {
                    return Err(refuse(format!(
                        "kernel `{}`: dynamic allocation `{}` of element type {:?} has no CUDA spelling",
                        k.name, a.name, a.elem
                    )));
                }
            }
            // A `Private` allocation is a per-thread register array (`pv<i>`), declared at the top of the kernel (ROADMAP S12a-4).
            (MemorySpace::Private, Extent::Static(_)) => {
                if alloc_ctype(a.elem).is_none() && half_ctype(a.elem).is_none() {
                    return Err(refuse(format!(
                        "kernel `{}`: allocation `{}` of element type {:?} has no CUDA spelling",
                        k.name, a.name, a.elem
                    )));
                }
            }
            // A `Tensor` allocation (tensor memory, `tcgen05`) is not an array here: it is the 32-bit tensor-memory ADDRESS that
            // `tcgen05.alloc` writes, kept in one `__shared__` word. Its element type is the tensor element type (F32, I32 or U32).
            (MemorySpace::Tensor, Extent::Static(_)) => {
                if !matches!(
                    a.elem,
                    ElementKind::F32 | ElementKind::I32 | ElementKind::U32
                ) {
                    return Err(refuse(format!(
                        "kernel `{}`: `Tensor` allocation `{}` of element type {:?} is not lowered (F32, I32 or U32)",
                        k.name, a.name, a.elem
                    )));
                }
            }
            // The opaque tile statements (`TileLoad`, `TileMma`, `TileFill`, `TileStore`, unpopped 0.62) are held: a `Tile` allocation is declined by name.
            (MemorySpace::Tile, _) => {
                return Err(refuse(format!(
                    "kernel `{}`: allocation `{}` in `Tile` memory has no CUDA spelling (the tile statements are not lowered; ROADMAP B1 hold)",
                    k.name, a.name
                )));
            }
            (space, extent) => {
                return Err(refuse(format!(
                    "kernel `{}`: allocation `{}` ({space:?}, {extent:?}) is not lowered yet (`Shared` arrays, static `Private` arrays and `Tensor` allocations only)",
                    k.name, a.name
                )));
            }
        }
    }

    if k.allocs
        .iter()
        .filter(|a| matches!(a.extent, Extent::Param(_)))
        .count()
        > 1
    {
        return Err(refuse(format!(
            "kernel `{}`: more than one dynamic allocation is not lowered (CUDA has one dynamic shared region)",
            k.name
        )));
    }

    let block = layout(k)?;
    let nptr = k
        .params
        .iter()
        .filter(|p| matches!(p.kind, ParamKind::Buffer { .. }))
        .count() as u32;
    if 8 * nptr + block.size > MAX_PARAM_BYTES {
        return Err(refuse(format!(
            "kernel `{}`: pointers plus the argument block are {} bytes, above the {MAX_PARAM_BYTES}-byte kernel-parameter limit",
            k.name,
            8 * nptr + block.size
        )));
    }

    // What each pointer local may name: read-only memory, or a parameter whose callee-side role is `Read`.
    let mut ptr_const = pointer_constness(k);
    for p in &k.params {
        if let ParamKind::Pointer {
            role: BufferRole::Read,
            local,
            ..
        } = &p.kind
        {
            ptr_const[*local as usize] = true;
        }
    }
    // Pointers, in parameter order: a buffer's `p<i>`, a pointer parameter's native `T* l<local>`.
    let mut ptrs = Vec::new();
    let mut pointer_param_locals = Vec::new();
    for (i, p) in k.params.iter().enumerate() {
        if let ParamKind::Pointer { local, space, .. } = &p.kind {
            // A launched entry function has none (the host supplies no pointer); a called one takes a stated `Global` pointer by value.
            if !device_fn || !matches!(space, MemorySpace::Global) {
                return Err(refuse(format!(
                    "kernel `{}`: pointer parameter `{}` in space {space:?} is lowered only on a called function, in the `Global` space (not `Generic`, not `Constant`)",
                    k.name, p.name
                )));
            }
            let t = pointer_ctype(k, *local, &ptr_const)?;
            ptrs.push(format!("{t} l{local}"));
            pointer_param_locals.push(*local);
        }
        if let ParamKind::Buffer { elem, role, .. } = &p.kind {
            let t = alloc_ctype(*elem)
                .or_else(|| value_ctype(*elem))
                .or_else(|| is_nibble(*elem).then(|| "unsigned char".to_string()))
                .ok_or_else(|| {
                    refuse(format!(
                        "kernel `{}`: buffer `{}` of element type {elem:?} has no CUDA spelling",
                        k.name, p.name
                    ))
                })?;
            let q = if matches!(role, BufferRole::Read) {
                "const "
            } else {
                ""
            };
            ptrs.push(format!("{q}{t}* p{i}"));
        }
    }

    let mut cx = Cx {
        k,
        tys: k.locals.iter().map(|d| d.ty()).collect(),
        scalar_local: vec![None; k.locals.len()],
        out: String::new(),
        depth: 1,
        fresh: 0,
        async_used: false,
        tcgen05_used: false,
        mapa_used: false,
        cluster_shared_used: false,
        wgmma_used: false,
        wgmma_d: Vec::new(),
        mbar_used: false,
        mma_used: false,
        bulk_used: false,
        gather_used: false,
        scatter_used: false,
        atomicity_used: false,
        tile_allocs: Vec::new(),
        flagged: false,
        children,
        launch_used: false,
        ptr_const,
        devs,
        device_fn,
    };
    for (i, p) in k.params.iter().enumerate() {
        match &p.kind {
            ParamKind::Scalar { local, .. } => {
                cx.scalar_local[*local as usize] = Some(format!("s{i}"));
            }
            ParamKind::Struct { fields } => {
                for (j, f) in fields.iter().enumerate() {
                    cx.scalar_local[f.local as usize] = Some(format!("p{i}_f{j}"));
                }
            }
            _ => {}
        }
    }
    for (i, a) in k.allocs.iter().enumerate() {
        if let Extent::Param(_) = a.extent {
            let t = alloc_ctype(a.elem).unwrap_or_default();
            cx.line(&format!("extern __shared__ {t} sh{i}[];"));
        }
        if let Extent::Static(n) = a.extent {
            if matches!(a.space, MemorySpace::Tensor) {
                // The tensor-memory address `tcgen05.alloc` writes (one word per block); an ordinary access to it is refused.
                cx.line(&format!("__shared__ unsigned int tm{i};"));
            } else if matches!(a.space, MemorySpace::Private) {
                let t = alloc_ctype(a.elem)
                    .or_else(|| half_ctype(a.elem).map(str::to_string))
                    .unwrap_or_default();
                cx.line(&format!("{t} pv{i}[{n}];"));
            } else if is_half_tile(a.elem) && alloc_ctype(a.elem).is_none() {
                // ROADMAP S12a-5: a 16-bit float tile is raw bits (`unsigned short`), 128-byte aligned so a matrix descriptor (which drops the
                // low 4 address bits) can name it. An ordinary load or store of its elements stays refused (no compute type spells them).
                cx.line(&format!(
                    "__shared__ __align__(128) unsigned short sh{i}[{n}];"
                ));
            } else {
                let t = alloc_ctype(a.elem).unwrap_or_default();
                cx.line(&format!("__shared__ {t} sh{i}[{n}];"));
            }
        }
    }
    // Pointer locals (ROADMAP U9c): each is a native C pointer in its written space, declared up front and only ever assigned by a
    // `SetPtr`. No address, tag or bounds travels with it.
    for (i, d) in k.locals.iter().enumerate() {
        if d.pointer.is_some() && !pointer_param_locals.contains(&(i as u32)) {
            let t = pointer_ctype(k, i as u32, &cx.ptr_const)?;
            match d.array {
                // A block's shared array of native pointers (`KernelFn::shared_pointer_arrays`): one per block, in `Shared` memory, in
                // the space its pointers state (the checker refuses `Generic` and `Private`). An element read before any store is a trap in
                // the model, so nothing is cleared here; two threads' unordered accesses are a data race, as for any `Shared` element.
                Some(n) if k.shared_pointer_arrays.contains(&(i as u32)) => {
                    cx.line(&format!("__shared__ {t} l{i}[{n}];"))
                }
                // The kernel's own per-thread array of native pointers, all unset until a `StorePtr` writes an element.
                Some(n) => cx.line(&format!("{t} l{i}[{n}] = {{}};")),
                None => cx.line(&format!("{t} l{i} = nullptr;")),
            }
        }
    }
    // A called function's result local is declared once, here, and its `Let` assigns.
    if let (true, Some(r)) = (device_fn, k.result) {
        let t = cx.local_ctype(r)?;
        cx.line(&format!("{t} l{r} = ({t})0;"));
    }
    if k.launch.is_none() && !device_fn {
        // No launch shape: one logical thread. Whatever grid a launcher uses, only thread 0 of block 0 runs the body.
        cx.line("if ((threadIdx.x | threadIdx.y | threadIdx.z | blockIdx.x | blockIdx.y | blockIdx.z) != 0u) return;");
    }
    cx.block(&k.body)?;
    if let (true, Some(r)) = (device_fn, k.result) {
        // The result local is declared once, at the top, so that a `return` anywhere can name it: its first top-level declaring statement
        // (a `Let`, a `Load`, ...) becomes an assignment. One declared only inside a nested scope is refused by name.
        let t = cx.local_ctype(r)?;
        let top = "    ".repeat(cx.depth);
        let start = cx.out.find(&format!("{t} l{r} = ({t})0;\n")).unwrap_or(0);
        let tail = &cx.out[start..];
        let mut found = None;
        let mut at = 0;
        for (n, line) in tail.split_inclusive('\n').enumerate() {
            if n > 0
                && let Some(rest) = line.strip_prefix(&format!("{top}{t} l{r}"))
                && (rest.starts_with(" =") || rest.starts_with(";\n"))
            {
                found = Some((start + at, line.len(), rest.starts_with(";\n")));
                break;
            }
            at += line.len();
        }
        match found {
            Some((pos, len, bare)) => {
                let new = if bare {
                    String::new()
                } else {
                    cx.out[pos..pos + len].replacen(&format!("{t} l{r}"), &format!("l{r}"), 1)
                };
                cx.out.replace_range(pos..pos + len, &new);
            }
            None => {
                return Err(refuse(format!(
                    "kernel `{}`: the result local {r} is declared only inside a nested scope: not lowered by the CUDA backend yet",
                    k.name
                )));
            }
        }
        cx.line(&format!("return l{r};"));
    }

    // After a wait the compiler must not have read a `D` register early: an empty `asm` on every fragment register pins them.
    if cx.wgmma_used {
        let barrier: String = cx
            .wgmma_d
            .iter()
            .flat_map(|&(d, regs)| {
                (0..regs).map(move |i| format!("asm volatile(\"\" : \"+f\"(pv{d}[{i}])); "))
            })
            .collect();
        cx.out = cx.out.replace(WGMMA_REGISTER_BARRIER, barrier.trim_end());
    }

    // A tensor-map copy's shared tile is declared 128-byte aligned (a half tile already is).
    for &d in &cx.tile_allocs {
        let decl = &k.allocs[d as usize];
        // An alignment cannot be stated on the dynamic region.
        if matches!(decl.extent, Extent::Param(_)) {
            return Err(refuse(format!(
                "kernel `{}`: a tensor-map access to dynamic allocation `{}` is not lowered",
                k.name, decl.name
            )));
        }
        if let Some(t) = alloc_ctype(decl.elem) {
            cx.out = cx.out.replace(
                &format!("__shared__ {t} sh{d}["),
                &format!("__shared__ __align__(128) {t} sh{d}["),
            );
        }
    }

    let (name, sname) = if device_fn {
        fn_symbols(&ident(&k.name))
    } else {
        symbols(&ident(&k.name))
    };
    let mut types = format!("struct {sname} {{\n");
    for f in &block.fields {
        types.push_str(&format!("    {}\n", f.decl));
    }
    types.push_str("};\n");
    types.push_str(&format!(
        "static_assert(sizeof({sname}) == {} && alignof({sname}) == {}, \"{sname}: argument block layout differs from KernelInterface::params_block\");\n",
        block.size, block.align
    ));
    let mut notes = String::new();
    if cx.async_used {
        notes.push_str("#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800\n#error \"cp.async needs sm_80 or newer\"\n#endif\n");
    }
    if cx.tcgen05_used {
        notes.push_str("#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1000\n#error \"tcgen05 needs sm_100a\"\n#endif\n");
    }
    if cluster.is_some() {
        notes.push_str("#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900\n#error \"a thread block cluster launch needs sm_90\"\n#endif\n");
    }
    if cx.cluster_shared_used {
        notes.push_str("#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900\n#error \".shared::cluster loads and stores need sm_90\"\n#endif\n");
    }
    if cx.mapa_used {
        notes.push_str("#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900\n#error \"mapa (a pointer into another block's shared memory) needs sm_90\"\n#endif\n");
    }
    if cx.wgmma_used {
        notes.push_str("#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 900\n#error \"wgmma needs sm_90a\"\n#endif\n");
    }
    if cx.mbar_used {
        notes.push_str("#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800\n#error \"mbarrier needs sm_80 or newer\"\n#endif\n");
    }
    if cx.bulk_used {
        notes.push_str("#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900\n#error \"tensor-map copies and expect_tx need sm_90 or newer\"\n#endif\n");
    }
    if cx.gather_used {
        notes.push_str("#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1000\n#error \"tile::gather4 needs sm_100 or newer\"\n#endif\n");
    }
    if cx.scatter_used {
        notes.push_str("#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1000\n#error \"tile::scatter4 needs sm_100a\"\n#endif\n");
    }
    if cx.atomicity_used {
        notes.push_str("#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1000\n#error \"tensormap.replace swizzle_atomicity needs sm_100 or newer\"\n#endif\n");
    }
    let dp4a_used = cx.out.contains("\"dp4a.");
    if dp4a_used {
        notes.push_str("#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 610\n#error \"dp4a needs sm_61 or newer\"\n#endif\n");
    }
    if cx.mma_used {
        notes.push_str("#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800\n#error \"mma.sync needs sm_80 or newer\"\n#endif\n");
    }
    if cx.flagged {
        notes.push_str("// Lowers an asynchronous-copy or collective statement for CUDA on NVIDIA only (board 434 C).\n");
    }
    if cx.launch_used {
        notes.push_str("// Lowers LaunchGrid for CUDA on NVIDIA only (board 539).\n");
    }
    let bounds_attr = bounds.map_or(String::new(), |t| format!("__launch_bounds__({t}) "));
    let cluster_attr = cluster.map_or(String::new(), |[x, y, z]| {
        format!("__cluster_dims__({x}, {y}, {z}) ")
    });
    let mut params = ptrs;
    params.push(format!("{sname} a"));
    let signature = if device_fn {
        let ret = match k.result {
            Some(r) => cx.local_ctype(r)?,
            None => "void".to_string(),
        };
        format!("__device__ {ret} {name}({})", params.join(", "))
    } else {
        format!(
            "extern \"C\" __global__ void {cluster_attr}{bounds_attr}{name}({})",
            params.join(", ")
        )
    };

    let mut pb = ParamsBlock::new(block.size, block.align);
    for f in &block.fields {
        for (n, t, o) in &f.parts {
            pb = pb.with_field(ParamsBlockField::new(n.clone(), *o, *t));
        }
    }
    let mut iface = KernelInterface::of(k)
        .with_entry_symbol(name.clone())
        .with_params_block(pb);
    if let Some(t) = bounds {
        iface = iface.with_launch_bounds(LaunchBounds::new(t, None));
    }
    if cx.async_used {
        iface = iface.with_requires("cp.async (sm_80 or newer)");
    }
    if cx.tcgen05_used {
        iface = iface.with_requires("tcgen05 (sm_100a)");
    }
    if cx.wgmma_used {
        iface = iface.with_requires("wgmma (sm_90a only)");
    }
    if cluster.is_some() {
        iface = iface.with_requires("a thread block cluster launch (sm_90 or newer)");
    }
    if cx.mapa_used {
        iface = iface
            .with_requires("mapa, a pointer into another block's shared memory (sm_90 or newer)");
    }
    if cx.mbar_used {
        iface = iface.with_requires("mbarrier (sm_80 or newer)");
    }
    if cx.bulk_used {
        iface = iface
            .with_requires("tensor-map copies and mbarrier transaction counts (sm_90 or newer)");
    }
    if cx.gather_used {
        iface = iface.with_requires("tile::gather4 (sm_100 or newer)");
    }
    if cx.scatter_used {
        iface = iface.with_requires("tile::scatter4 (sm_100a)");
    }
    if cx.atomicity_used {
        iface = iface.with_requires("tensormap.replace swizzle_atomicity (sm_100 or newer)");
    }
    if dp4a_used {
        iface = iface.with_requires("dp4a (sm_61 or newer)");
    }
    if cx.mma_used {
        iface = iface.with_requires("mma.sync (sm_80 or newer)");
    }
    if cx.launch_used {
        iface = iface.with_requires(
            "dynamic parallelism (CUDA 12 or newer, relocatable device code linked with cudadevrt)",
        );
    }
    Ok(Lowered {
        name,
        types,
        notes,
        signature,
        body: cx.out,
        interface: iface,
    })
}
