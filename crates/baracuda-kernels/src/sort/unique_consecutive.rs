// SPDX-License-Identifier: MIT OR Apache-2.0
//! `unique_consecutive` plan — emit one cell per run-start in each row.
//!
//! `torch.unique_consecutive`: each maximal run of equal neighbours becomes one cell, in row order. Input need not be sorted.
//!
//! - `values[row][k]` is the first element of the k-th run, `counts[row][k]` the run LENGTH, `counter[row]` the actual number of runs (it can
//!   exceed `max_unique`; the extra runs are dropped and cells past the counter are untouched).
//! - Equality is `==`: every NaN is its own run (NaN != NaN, as torch), `-0.0` and `+0.0` are one run (the first element's sign is kept).
//! - Up to 0.1.0-alpha.210 the output slots were numbered by an atomic counter (block-race order, NOT row order) and `counts` was always 1;
//!   both are fixed (ordered scan-based compaction, no atomics for slot numbering).
//!
//! Dtype coverage: `f32, f64, i32, i64, f16, bf16`. Set-valued — no BW.

use core::ffi::c_void;
use core::marker::PhantomData;

use baracuda_cutlass::{Error, Result};
use baracuda_driver::Stream;
use baracuda_kernels_types::{
    ArchSku, BackendKind, Element, ElementKind, KernelSku, MathPrecision, OpCategory,
    PlanPreference, PrecisionGuarantee, SortKind, TensorMut, TensorRef, Workspace,
};

use super::map_status;

/// Descriptor for a `unique_consecutive` op.
#[derive(Copy, Clone, Debug)]
pub struct UniqueConsecutiveDescriptor {
    /// Number of independent rows.
    pub batch: i32,
    /// Length of each input row.
    pub row_len: i32,
    /// Maximum number of unique values the output table can hold per
    /// row. Set to `row_len` for a worst-case-safe bound.
    pub max_unique: i32,
    /// Reserved: the run-length `counts` are always written (the `counts` tensor is a required argument).
    pub return_counts: bool,
    /// Value element type.
    pub element: ElementKind,
}

/// Args bundle for a `unique_consecutive` launch.
#[derive(Debug)]
pub struct UniqueConsecutiveArgs<'a, T: Element> {
    /// Input `[batch, row_len]`.
    pub input: TensorRef<'a, T, 2>,
    /// Output values `[batch, max_unique]` (filled left-to-right per
    /// row up to the actual unique count).
    pub values: TensorMut<'a, T, 2>,
    /// Optional output per-cell counts `[batch, max_unique]`.
    pub counts: TensorMut<'a, i32, 2>,
    /// Per-row counter `[batch]` — post-launch holds the actual
    /// unique count per row.
    pub counter: TensorMut<'a, i32, 1>,
}

/// `unique_consecutive` plan.
///
/// Emits one cell per run-start in each row (PyTorch
/// `torch.unique_consecutive`). Input is expected to be pre-sorted,
/// or the caller wants only consecutive-equal runs collapsed.
///
/// **When to use**: dedup runs after a sort, or unique-detection on
/// already-sorted data. For full unique-of-row use
/// [`UniquePlan`](crate::UniquePlan), which composes sort + this.
/// Set-valued — no BW.
///
/// **Dtypes**: `{f32, f64, i32, i64, f16, bf16}`.
///
/// **Shape limits**: `[batch, row_len]` input; `[batch, max_unique]`
/// outputs; `[batch]` counter. `max_unique == row_len` is the
/// worst-case-safe bound.
///
/// **Workspace**: none.
///
/// **Precision guarantee**: **non-deterministic ordering** — slot
/// assignment uses a per-row atomic counter (block-race order). The
/// *set* of detected uniques is data-determined; only the row
/// ordering varies. Callers needing input-order output should sort
/// the result on `[batch, counter]` rows afterward.
#[derive(Debug)]
pub struct UniqueConsecutivePlan<T: Element> {
    desc: UniqueConsecutiveDescriptor,
    sku: KernelSku,
    _marker: PhantomData<T>,
}

impl<T: Element> UniqueConsecutivePlan<T> {
    /// Pick a kernel for `desc`.
    pub fn select(
        _stream: &Stream,
        desc: &UniqueConsecutiveDescriptor,
        _pref: PlanPreference,
    ) -> Result<Self> {
        if desc.element != T::KIND {
            return Err(Error::Unsupported(
                "baracuda-kernels::UniqueConsecutivePlan: descriptor element != type parameter T",
            ));
        }
        if desc.batch < 0 || desc.row_len < 0 || desc.max_unique < 0 {
            return Err(Error::InvalidProblem(
                "baracuda-kernels::UniqueConsecutivePlan: batch / row_len / max_unique \
                 must be non-negative",
            ));
        }
        if !matches!(
            T::KIND,
            ElementKind::F32
                | ElementKind::F64
                | ElementKind::I32
                | ElementKind::I64
                | ElementKind::F16
                | ElementKind::Bf16
        ) {
            return Err(Error::Unsupported(
                "baracuda-kernels::UniqueConsecutivePlan: dtype must be f32 / f64 / i32 / i64 / f16 / bf16",
            ));
        }
        let sku = build_unique_sku::<T>(SortKind::UniqueConsecutive);
        Ok(Self {
            desc: *desc,
            sku,
            _marker: PhantomData,
        })
    }

    /// Validate args.
    pub fn can_implement(&self, args: &UniqueConsecutiveArgs<'_, T>) -> Result<()> {
        crate::view_check::check_fits(&args.input)?;
        crate::view_check::check_fits(&args.values)?;
        crate::view_check::check_fits(&args.counts)?;
        crate::view_check::check_fits(&args.counter)?;
        if args.input.shape() != [self.desc.batch, self.desc.row_len] {
            return Err(Error::InvalidProblem(
                "baracuda-kernels::UniqueConsecutivePlan: input shape != [batch, row_len]",
            ));
        }
        if args.values.shape() != [self.desc.batch, self.desc.max_unique] {
            return Err(Error::InvalidProblem(
                "baracuda-kernels::UniqueConsecutivePlan: values shape != [batch, max_unique]",
            ));
        }
        if args.counts.shape() != [self.desc.batch, self.desc.max_unique] {
            return Err(Error::InvalidProblem(
                "baracuda-kernels::UniqueConsecutivePlan: counts shape != [batch, max_unique]",
            ));
        }
        if args.counter.shape() != [self.desc.batch] {
            return Err(Error::InvalidProblem(
                "baracuda-kernels::UniqueConsecutivePlan: counter shape != [batch]",
            ));
        }
        Ok(())
    }

    /// Workspace size in bytes.
    #[inline]
    pub fn workspace_size(&self) -> usize {
        0
    }

    /// Identity of the kernel this plan picked.
    #[inline]
    pub fn sku(&self) -> KernelSku {
        self.sku
    }

    /// Numerical guarantees for this plan's kernel.
    #[inline]
    pub fn precision_guarantee(&self) -> PrecisionGuarantee {
        self.sku.precision_guarantee
    }

    /// Launch.
    pub fn run(
        &self,
        stream: &Stream,
        _workspace: Workspace<'_>,
        args: UniqueConsecutiveArgs<'_, T>,
    ) -> Result<()> {
        self.can_implement(&args)?;
        if self.desc.batch == 0 {
            return Ok(());
        }
        let in_ptr = args.input.data().as_raw().0 as *const c_void;
        let vals_ptr = args.values.data().as_raw().0 as *mut c_void;
        let counts_ptr = args.counts.data().as_raw().0 as *mut c_void;
        let counter_ptr = args.counter.data().as_raw().0 as *mut c_void;
        let stream_ptr = stream.as_raw();

        let status = match T::KIND {
            ElementKind::F32 => unsafe {
                baracuda_kernels_sys::baracuda_kernels_unique_consecutive_f32_run(
                    self.desc.batch,
                    self.desc.row_len,
                    self.desc.max_unique,
                    in_ptr,
                    vals_ptr,
                    counts_ptr,
                    counter_ptr,
                    core::ptr::null_mut(),
                    0,
                    stream_ptr,
                )
            },
            ElementKind::F16 => unsafe {
                baracuda_kernels_sys::baracuda_kernels_unique_consecutive_f16_run(
                    self.desc.batch,
                    self.desc.row_len,
                    self.desc.max_unique,
                    in_ptr,
                    vals_ptr,
                    counts_ptr,
                    counter_ptr,
                    core::ptr::null_mut(),
                    0,
                    stream_ptr,
                )
            },
            ElementKind::Bf16 => unsafe {
                baracuda_kernels_sys::baracuda_kernels_unique_consecutive_bf16_run(
                    self.desc.batch,
                    self.desc.row_len,
                    self.desc.max_unique,
                    in_ptr,
                    vals_ptr,
                    counts_ptr,
                    counter_ptr,
                    core::ptr::null_mut(),
                    0,
                    stream_ptr,
                )
            },
            ElementKind::F64 => unsafe {
                baracuda_kernels_sys::baracuda_kernels_unique_consecutive_f64_run(
                    self.desc.batch,
                    self.desc.row_len,
                    self.desc.max_unique,
                    in_ptr,
                    vals_ptr,
                    counts_ptr,
                    counter_ptr,
                    core::ptr::null_mut(),
                    0,
                    stream_ptr,
                )
            },
            ElementKind::I32 => unsafe {
                baracuda_kernels_sys::baracuda_kernels_unique_consecutive_i32_run(
                    self.desc.batch,
                    self.desc.row_len,
                    self.desc.max_unique,
                    in_ptr,
                    vals_ptr,
                    counts_ptr,
                    counter_ptr,
                    core::ptr::null_mut(),
                    0,
                    stream_ptr,
                )
            },
            ElementKind::I64 => unsafe {
                baracuda_kernels_sys::baracuda_kernels_unique_consecutive_i64_run(
                    self.desc.batch,
                    self.desc.row_len,
                    self.desc.max_unique,
                    in_ptr,
                    vals_ptr,
                    counts_ptr,
                    counter_ptr,
                    core::ptr::null_mut(),
                    0,
                    stream_ptr,
                )
            },
            _ => {
                return Err(Error::Unsupported(
                    "baracuda-kernels::UniqueConsecutivePlan::run reached an unimplemented dtype",
                ));
            }
        };
        map_status(status)
    }
}

/// Build SKU for unique-family ops — atomic-counter output is NOT
/// deterministic in slot order, so we tag accordingly.
pub(crate) fn build_unique_sku<T: Element>(op: SortKind) -> KernelSku {
    let precision_guarantee = PrecisionGuarantee {
        math_precision: if T::KIND == ElementKind::F64 {
            MathPrecision::F64
        } else {
            MathPrecision::F32
        },
        accumulator: T::KIND,
        bit_stable_on_same_hardware: false,
        deterministic: false,
    };
    KernelSku {
        category: OpCategory::Sorting,
        op: op as u16,
        element: T::KIND,
        aux_element: Some(ElementKind::I32),
        layout: None,
        epilogue: None,
        arch: ArchSku::Sm80,
        backend: BackendKind::Bespoke,
        precision_guarantee,
    }
}
