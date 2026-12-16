// SPDX-License-Identifier: MIT OR Apache-2.0
//! Manifold-Constrained Hyper-Connections, **dynamic-H forward** (ROADMAP SA-31).
//!
//! The static plan ([`HyperConnectionPlan`](super::HyperConnectionPlan)) takes `h_pre`, `h_post` and `h_res` as fixed vectors.
//! Here they are computed per batch row from the input, as in the paper's dynamic form: with
//! `xf = bf16(x_expanded[b])` flattened to `n * C` values and `rms = sqrt(mean(xf^2) + 1e-5)`,
//!
//! ```text
//! proj      = (xf / rms) . phi^T                      phi = [phi_pre; phi_post; phi_res], (2n + n^2) rows of n * C bf16
//! h_pre     = sigmoid(alpha_pre  * proj[0..n)       + b_pre)
//! h_post    = 2 sigmoid(alpha_post * proj[n..2n)    + b_post)
//! M         = Sinkhorn-Knopp(exp(alpha_res * proj[2n..) + b_res))       one `n x n` matrix per row
//! y_norm    = RMSNorm(sum_i h_pre[i] * x[b, i, :]) * gamma
//! out[b, i] = sum_j M[i, j] * x[b, j] + h_post[i] * y_norm
//! ```
//!
//! `x_expanded` and `out` are f32, `rmsnorm_weight` and the three `phi` blocks are bf16, the biases are f32.
//! Every activation goes through the vendored `fast_exp`, which clamps its argument to at most 20, so a logit above 20 saturates
//! (`h_res` entries cap at `e^20` before Sinkhorn; `sigmoid` of a very negative logit is not exactly 0).
//! **Shapes**: `n_streams` must be even and below 32, and `n_streams * hidden_dim` a multiple of 8: the projection is a
//! cuBLAS-Lt matmul whose rows must be 16-byte aligned, and the vendored code exits the process when Lt finds no algorithm,
//! so every other shape is declined before a handle is made. Forward only.

#[cfg(feature = "mhc")]
use core::ffi::c_void;

use baracuda_cutlass::{Error, Result};
use baracuda_driver::Stream;
use baracuda_kernels_types::{
    ArchSku, AttentionKind, BackendKind, ElementKind, KernelSku, MathPrecision, OpCategory,
    PlanPreference, PrecisionGuarantee, TensorMut, TensorRef,
};

/// Descriptor for a [`HyperConnectionDynamicPlan`].
#[derive(Copy, Clone, Debug)]
pub struct HyperConnectionDynamicDescriptor {
    /// Batch size, the outer dimension of `x_expanded`.
    pub batch: i32,
    /// Hidden dimension `C`.
    pub hidden_dim: i32,
    /// Number of residual streams `n`: even, in `2..32`.
    pub n_streams: i32,
    /// Sinkhorn-Knopp iterations, `1..=1000` (the paper uses 20).
    pub sinkhorn_iters: i32,
    /// Epsilon of the final RMSNorm and the Sinkhorn divide guard, finite and in `(0, 1)`.
    pub eps: f32,
}

/// Arguments of one dynamic-H forward.
#[derive(Debug)]
pub struct HyperConnectionDynamicArgs<'a> {
    /// Residual streams `[B, n, C]` f32.
    pub x_expanded: TensorRef<'a, f32, 3>,
    /// RMSNorm gamma `[C]` bf16.
    pub rmsnorm_weight: TensorRef<'a, half::bf16, 1>,
    /// Projection onto the pre logits `[n, n * C]` bf16.
    pub phi_pre: TensorRef<'a, half::bf16, 2>,
    /// Projection onto the post logits `[n, n * C]` bf16.
    pub phi_post: TensorRef<'a, half::bf16, 2>,
    /// Projection onto the residual-mixing logits `[n * n, n * C]` bf16.
    pub phi_res: TensorRef<'a, half::bf16, 2>,
    /// Bias of the pre logits `[n]` f32.
    pub b_pre: TensorRef<'a, f32, 1>,
    /// Bias of the post logits `[n]` f32.
    pub b_post: TensorRef<'a, f32, 1>,
    /// Bias of the residual-mixing logits `[n, n]` f32.
    pub b_res: TensorRef<'a, f32, 2>,
    /// Scale of the pre projection (the paper initialises the three to 0.01).
    pub alpha_pre: f32,
    /// Scale of the post projection.
    pub alpha_post: f32,
    /// Scale of the residual-mixing projection.
    pub alpha_res: f32,
    /// Output `[B, n, C]` f32.
    pub out: TensorMut<'a, f32, 3>,
}

/// The dynamic-H forward plan. Owns a native `MHCLayer*` handle (device scratch of about `B * n * C * 4` bytes plus the
/// `B * (2n + n^2)` projection); reuse it across calls. Not `Sync`-free to run concurrently on one handle: serialise calls.
#[derive(Debug)]
pub struct HyperConnectionDynamicPlan {
    desc: HyperConnectionDynamicDescriptor,
    sku: KernelSku,
    #[cfg(feature = "mhc")]
    handle: *mut c_void,
}

// The handle is device memory owned by this process; there is no `&mut` API on a shared handle (see `HyperConnectionPlan`).
unsafe impl Send for HyperConnectionDynamicPlan {}

impl HyperConnectionDynamicPlan {
    /// Whether `desc` is a shape this plan runs, without a device. `Ok` or the reason it is declined.
    pub fn validate(desc: &HyperConnectionDynamicDescriptor) -> Result<()> {
        if desc.batch <= 0 || desc.hidden_dim <= 0 || desc.n_streams <= 0 {
            return Err(Error::InvalidProblem(
                "baracuda-kernels::HyperConnectionDynamicPlan: batch / hidden_dim / n_streams must be positive",
            ));
        }
        if desc.n_streams >= 32 || desc.n_streams % 2 != 0 {
            return Err(Error::Unsupported(
                "baracuda-kernels::HyperConnectionDynamicPlan: n_streams must be even and below 32",
            ));
        }
        if desc.hidden_dim < desc.n_streams {
            return Err(Error::InvalidProblem(
                "baracuda-kernels::HyperConnectionDynamicPlan: hidden_dim < n_streams",
            ));
        }
        if (i64::from(desc.n_streams) * i64::from(desc.hidden_dim)) % 8 != 0 {
            return Err(Error::Unsupported(
                "baracuda-kernels::HyperConnectionDynamicPlan: n_streams * hidden_dim must be a multiple of 8 \
                 (16-byte aligned bf16 projection rows)",
            ));
        }
        if desc.sinkhorn_iters <= 0 || desc.sinkhorn_iters > 1000 {
            return Err(Error::InvalidProblem(
                "baracuda-kernels::HyperConnectionDynamicPlan: sinkhorn_iters must be in 1..=1000",
            ));
        }
        if !(desc.eps.is_finite() && desc.eps > 0.0 && desc.eps < 1.0) {
            return Err(Error::InvalidProblem(
                "baracuda-kernels::HyperConnectionDynamicPlan: eps must be finite and in (0, 1)",
            ));
        }
        Ok(())
    }

    /// Build a plan for `desc`; allocates the native scratch on the current CUDA context.
    pub fn select(
        _stream: &Stream,
        desc: &HyperConnectionDynamicDescriptor,
        _pref: PlanPreference,
    ) -> Result<Self> {
        Self::validate(desc)?;
        let sku = KernelSku {
            category: OpCategory::Attention,
            op: AttentionKind::HyperConnection as u16,
            element: ElementKind::F32,
            aux_element: Some(ElementKind::Bf16),
            layout: None,
            epilogue: None,
            arch: ArchSku::Sm80,
            backend: BackendKind::Bespoke,
            precision_guarantee: PrecisionGuarantee {
                math_precision: MathPrecision::F32,
                accumulator: ElementKind::F32,
                bit_stable_on_same_hardware: true,
                deterministic: true,
            },
        };
        #[cfg(feature = "mhc")]
        {
            // SAFETY: plain value arguments.
            super::map_status(unsafe {
                baracuda_kernels_sys::baracuda_kernels_mhc_layer_dynamic_bf16_can_implement(
                    desc.batch,
                    desc.hidden_dim,
                    desc.n_streams,
                )
            })?;
            // SAFETY: plain value arguments; the function returns an owned handle or null.
            let handle = unsafe {
                baracuda_kernels_sys::baracuda_kernels_mhc_layer_dynamic_bf16_create(
                    desc.batch,
                    desc.hidden_dim,
                    desc.n_streams,
                    desc.sinkhorn_iters,
                    desc.eps,
                )
            };
            if handle.is_null() {
                return Err(Error::Unsupported(
                    "baracuda-kernels::HyperConnectionDynamicPlan: native MHCLayer init failed",
                ));
            }
            Ok(Self {
                desc: *desc,
                sku,
                handle,
            })
        }
        #[cfg(not(feature = "mhc"))]
        {
            let _ = sku;
            Err(Error::Unsupported(
                "baracuda-kernels::HyperConnectionDynamicPlan: build with the `mhc` cargo feature",
            ))
        }
    }

    /// Check `args` against the descriptor (shapes, contiguity, buffer sizes).
    pub fn can_implement(&self, args: &HyperConnectionDynamicArgs<'_>) -> Result<()> {
        crate::view_check::check_dense_contiguous(&args.x_expanded)?;
        crate::view_check::check_dense_contiguous(&args.rmsnorm_weight)?;
        crate::view_check::check_dense_contiguous(&args.phi_pre)?;
        crate::view_check::check_dense_contiguous(&args.phi_post)?;
        crate::view_check::check_dense_contiguous(&args.phi_res)?;
        crate::view_check::check_dense_contiguous(&args.b_pre)?;
        crate::view_check::check_dense_contiguous(&args.b_post)?;
        crate::view_check::check_dense_contiguous(&args.b_res)?;
        crate::view_check::check_dense_contiguous(&args.out)?;
        let (b, n, c) = (self.desc.batch, self.desc.n_streams, self.desc.hidden_dim);
        let shape = |ok: bool, what: &'static str| -> Result<()> {
            if ok {
                Ok(())
            } else {
                Err(Error::InvalidProblem(what))
            }
        };
        shape(
            args.x_expanded.shape() == [b, n, c],
            "baracuda-kernels::HyperConnectionDynamicPlan: x_expanded shape mismatch with [B, n, C]",
        )?;
        shape(
            args.out.shape() == [b, n, c],
            "baracuda-kernels::HyperConnectionDynamicPlan: out shape mismatch with [B, n, C]",
        )?;
        shape(
            args.rmsnorm_weight.shape() == [c],
            "baracuda-kernels::HyperConnectionDynamicPlan: rmsnorm_weight shape mismatch with [C]",
        )?;
        shape(
            args.phi_pre.shape() == [n, n * c] && args.phi_post.shape() == [n, n * c],
            "baracuda-kernels::HyperConnectionDynamicPlan: phi_pre / phi_post shape mismatch with [n, n * C]",
        )?;
        shape(
            args.phi_res.shape() == [n * n, n * c],
            "baracuda-kernels::HyperConnectionDynamicPlan: phi_res shape mismatch with [n * n, n * C]",
        )?;
        shape(
            args.b_pre.shape() == [n] && args.b_post.shape() == [n] && args.b_res.shape() == [n, n],
            "baracuda-kernels::HyperConnectionDynamicPlan: bias shape mismatch with [n] / [n] / [n, n]",
        )?;
        shape(
            args.alpha_pre.is_finite() && args.alpha_post.is_finite() && args.alpha_res.is_finite(),
            "baracuda-kernels::HyperConnectionDynamicPlan: the alpha scales must be finite",
        )?;
        Ok(())
    }

    /// Identity of the kernel SKU this plan dispatches to.
    #[inline]
    pub fn sku(&self) -> KernelSku {
        self.sku
    }

    /// Numerical guarantees: deterministic and bit-stable on the same hardware (no atomics on the forward path).
    #[inline]
    pub fn precision_guarantee(&self) -> PrecisionGuarantee {
        self.sku.precision_guarantee
    }

    /// Run the forward. `&mut self`: the native handle keeps per-call state, so calls on one plan are serialised.
    pub fn run(&mut self, stream: &Stream, args: HyperConnectionDynamicArgs<'_>) -> Result<()> {
        self.can_implement(&args)?;
        #[cfg(feature = "mhc")]
        {
            // SAFETY: every pointer is a checked view of a live device buffer with the shape `can_implement` verified; `out` does
            // not alias an input (the borrow checker keeps a `TensorMut` unique); the handle is owned by `self`.
            let status = unsafe {
                baracuda_kernels_sys::baracuda_kernels_mhc_layer_dynamic_bf16_run(
                    self.handle,
                    args.x_expanded.data().as_raw().0 as *const c_void,
                    args.rmsnorm_weight.data().as_raw().0 as *const c_void,
                    args.phi_pre.data().as_raw().0 as *const c_void,
                    args.phi_post.data().as_raw().0 as *const c_void,
                    args.phi_res.data().as_raw().0 as *const c_void,
                    args.b_pre.data().as_raw().0 as *const c_void,
                    args.b_post.data().as_raw().0 as *const c_void,
                    args.b_res.data().as_raw().0 as *const c_void,
                    args.alpha_pre,
                    args.alpha_post,
                    args.alpha_res,
                    args.out.data().as_raw().0 as *mut c_void,
                    self.desc.batch,
                    self.desc.hidden_dim,
                    self.desc.n_streams,
                    stream.as_raw(),
                )
            };
            super::map_status(status)
        }
        #[cfg(not(feature = "mhc"))]
        {
            let _ = (stream, args);
            Err(Error::Unsupported(
                "baracuda-kernels::HyperConnectionDynamicPlan: build with the `mhc` cargo feature",
            ))
        }
    }
}

impl Drop for HyperConnectionDynamicPlan {
    fn drop(&mut self) {
        #[cfg(feature = "mhc")]
        {
            if !self.handle.is_null() {
                // SAFETY: the handle came from `create` and is destroyed exactly once.
                unsafe {
                    baracuda_kernels_sys::baracuda_kernels_mhc_layer_static_bf16_destroy(
                        self.handle,
                    );
                }
                self.handle = core::ptr::null_mut();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn desc(batch: i32, c: i32, n: i32) -> HyperConnectionDynamicDescriptor {
        HyperConnectionDynamicDescriptor {
            batch,
            hidden_dim: c,
            n_streams: n,
            sinkhorn_iters: 20,
            eps: 1e-5,
        }
    }

    #[test]
    fn the_shapes_the_projection_can_run_are_admitted() {
        assert!(HyperConnectionDynamicPlan::validate(&desc(2, 64, 4)).is_ok());
        assert!(HyperConnectionDynamicPlan::validate(&desc(3, 16, 2)).is_ok());
        assert!(HyperConnectionDynamicPlan::validate(&desc(1, 8, 6)).is_ok());
    }

    #[test]
    fn every_other_shape_is_declined_before_a_handle_exists() {
        // An odd stream count, a row that is not 16-byte aligned, n >= 32, hidden_dim < n and nonpositive sizes.
        for d in [
            desc(2, 64, 3),
            desc(2, 17, 4),
            desc(2, 64, 32),
            desc(2, 2, 4),
            desc(0, 64, 4),
        ] {
            assert!(HyperConnectionDynamicPlan::validate(&d).is_err(), "{d:?}");
        }
        let mut bad = desc(2, 64, 4);
        bad.sinkhorn_iters = 0;
        assert!(HyperConnectionDynamicPlan::validate(&bad).is_err());
        bad = desc(2, 64, 4);
        bad.eps = f32::NAN;
        assert!(HyperConnectionDynamicPlan::validate(&bad).is_err());
    }
}
