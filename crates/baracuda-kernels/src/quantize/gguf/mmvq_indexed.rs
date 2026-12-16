// SPDX-License-Identifier: MIT OR Apache-2.0
//! Indexed matrix-vector multiply over a stack of BF16 weights.
//!
//! ```text
//! output[r, i] = sum_k weights[ids[r], i, k] * activations[r, k]
//! ```
//!
//! Every input row picks its own weight from a stack, as a sparse
//! mixture-of-experts layer does, so the shapes do not depend on the routing
//! and nothing has to be sorted by expert first. Compare
//! [`GgufMmvqBatchedPlan`](super::GgufMmvqBatchedPlan), which takes its routing
//! grouped by expert and shares one dtype between weights, input and output.
//!
//! The weights are one flat BF16 array `[n_stack, n_rows, n_cols]` with no
//! padding between weights (trailing elements are ignored). Activations and
//! output are f32. A row whose id is not below `n_stack` is written as NaN: the
//! ids live in device memory, so the plan cannot reject them.

use baracuda_cutlass::{Error, Result};
use baracuda_driver::Stream;
use baracuda_kernels_types::{
    ArchSku, BackendKind, ElementKind, KernelSku, MathPrecision, OpCategory, PlanPreference,
    PrecisionGuarantee, QuantizeKind, TensorMut, TensorRef, contiguous_stride,
};
use half::bf16;

use crate::quantize::map_status;

/// Dimensions of an indexed multiply.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct GgufMmvqIndexedDescriptor {
    /// Weights in the stack.
    pub n_stack: i32,
    /// Rows of one weight: the output width.
    pub n_rows: i32,
    /// Columns of one weight: the input width.
    pub n_cols: i32,
    /// Input rows.
    pub n_dispatch: i32,
}

/// Tensors of one launch. All are dense (contiguous, row-major).
#[derive(Debug)]
pub struct GgufMmvqIndexedArgs<'a> {
    /// `[n_stack * n_rows * n_cols]` BF16, possibly longer.
    pub weights: TensorRef<'a, bf16, 1>,
    /// `[n_dispatch, n_cols]`.
    pub activations: TensorRef<'a, f32, 2>,
    /// `[n_dispatch]`: the weight each input row is multiplied by.
    pub ids: TensorRef<'a, u32, 1>,
    /// `[n_dispatch, n_rows]`.
    pub output: TensorMut<'a, f32, 2>,
}

/// Plan for the indexed multiply. It needs no workspace.
#[derive(Debug)]
pub struct GgufMmvqIndexedPlan {
    desc: GgufMmvqIndexedDescriptor,
}

impl GgufMmvqIndexedPlan {
    /// Check the dimensions of `desc`.
    pub fn select(
        _stream: &Stream,
        desc: &GgufMmvqIndexedDescriptor,
        _pref: PlanPreference,
    ) -> Result<Self> {
        if desc.n_stack < 0 || desc.n_rows < 0 || desc.n_cols < 0 || desc.n_dispatch < 0 {
            return Err(Error::InvalidProblem(
                "GgufMmvqIndexedPlan: dimensions must be non-negative",
            ));
        }
        Ok(Self { desc: *desc })
    }

    /// Check shapes, strides and buffer lengths against the descriptor.
    pub fn can_implement(&self, args: &GgufMmvqIndexedArgs<'_>) -> Result<()> {
        crate::view_check::check_fits(&args.weights)?;
        crate::view_check::check_fits(&args.activations)?;
        crate::view_check::check_fits(&args.ids)?;
        crate::view_check::check_fits(&args.output)?;
        let d = &self.desc;
        if args.activations.shape() != [d.n_dispatch, d.n_cols]
            || args.ids.shape() != [d.n_dispatch]
            || args.output.shape() != [d.n_dispatch, d.n_rows]
        {
            return Err(Error::InvalidProblem(
                "GgufMmvqIndexedPlan: tensor shape does not match the descriptor",
            ));
        }
        if args.weights.stride() != [1]
            || args.ids.stride() != [1]
            || args.activations.stride() != contiguous_stride([d.n_dispatch, d.n_cols])
            || args.output.stride() != contiguous_stride([d.n_dispatch, d.n_rows])
        {
            return Err(Error::InvalidProblem(
                "GgufMmvqIndexedPlan: tensors must be contiguous",
            ));
        }
        let weights = (d.n_stack as i64)
            .checked_mul(d.n_rows as i64)
            .and_then(|n| n.checked_mul(d.n_cols as i64));
        if weights.is_none_or(|n| (args.weights.shape()[0] as i64) < n) {
            return Err(Error::InvalidProblem(
                "GgufMmvqIndexedPlan: weights shorter than n_stack * n_rows * n_cols",
            ));
        }
        Ok(())
    }

    /// Identity of the kernel.
    pub fn sku(&self) -> KernelSku {
        KernelSku {
            category: OpCategory::Quantization,
            op: QuantizeKind::GgufMmvq as u16,
            element: ElementKind::F32,
            aux_element: Some(ElementKind::Bf16),
            layout: None,
            epilogue: None,
            arch: ArchSku::Sm80,
            backend: BackendKind::Bespoke,
            precision_guarantee: self.precision_guarantee(),
        }
    }

    /// Numerical guarantees: one fixed summation order per element.
    pub fn precision_guarantee(&self) -> PrecisionGuarantee {
        PrecisionGuarantee {
            math_precision: MathPrecision::F32,
            accumulator: ElementKind::F32,
            bit_stable_on_same_hardware: true,
            deterministic: true,
        }
    }

    /// Launch on `stream`.
    pub fn run(&self, stream: &Stream, args: GgufMmvqIndexedArgs<'_>) -> Result<()> {
        self.can_implement(&args)?;
        let d = &self.desc;
        // SAFETY: `can_implement` showed every tensor is dense, has the shape
        // the descriptor names and lies inside its device slice; `output` is
        // held mutably, so it overlaps no input.
        let status = unsafe {
            baracuda_kernels_sys::baracuda_kernels_mmvq_indexed_bf16_f32_run(
                d.n_stack,
                d.n_rows,
                d.n_cols,
                d.n_dispatch,
                args.weights.data().as_raw().0 as *const _,
                args.activations.data().as_raw().0 as *const f32,
                args.ids.data().as_raw().0 as *const u32,
                args.output.data().as_raw().0 as *mut f32,
                stream.as_raw() as _,
            )
        };
        map_status(status)
    }
}
