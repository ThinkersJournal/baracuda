// SPDX-License-Identifier: MIT OR Apache-2.0
//! The hyper-connection plans take only row-major contiguous views.
//!
//! The kernels index every tensor densely (`base + flat index`), so a view with a stride that is not the row-major one
//! (a strided slice, a broadcast axis of stride 0) must be refused by `can_implement` / `run_backward` before a launch.
//! Each refusal test has a contiguous control built from the same buffers, so a refusal is not an unrelated failure.
//!
//! Gated behind `mhc` + `device-tests`: a plan needs a CUDA device.

#![cfg(feature = "mhc")]
#![cfg(feature = "device-tests")]

use baracuda_driver::{Context, Device, DeviceBuffer, Stream, init};
use baracuda_kernels::{
    ElementKind, HyperConnectionArgs, HyperConnectionBackwardArgs, HyperConnectionDescriptor,
    HyperConnectionDynamicArgs, HyperConnectionDynamicDescriptor, HyperConnectionDynamicPlan,
    HyperConnectionPlan, PlanPreference, TensorMut, TensorRef, contiguous_stride,
};
use half::bf16;

const B: i32 = 2;
const N: i32 = 4;
const C: i32 = 16;

fn setup() -> (Context, Stream) {
    init().expect("driver init");
    let device = Device::get(0).expect("device 0");
    let ctx = Context::new(&device).expect("context");
    let stream = Stream::new(&ctx).expect("stream");
    (ctx, stream)
}

fn refused<T>(r: Result<T, impl core::fmt::Debug>) -> bool {
    r.is_err()
}

fn desc() -> HyperConnectionDescriptor {
    HyperConnectionDescriptor {
        batch: B,
        hidden_dim: C,
        n_streams: N,
        sinkhorn_iters: 20,
        eps: 1e-5,
        element: ElementKind::F32,
    }
}

/// Buffers for one static-H forward. `x` and `out` hold `2 * B * N * C` elements so a stride-2 view of them fits.
struct Bufs {
    x: DeviceBuffer<f32>,
    one: DeviceBuffer<f32>,
    gamma: DeviceBuffer<bf16>,
    h_pre: DeviceBuffer<f32>,
    h_post: DeviceBuffer<f32>,
    h_res: DeviceBuffer<f32>,
    out: DeviceBuffer<f32>,
}

fn bufs(ctx: &Context) -> Bufs {
    let e = (B * N * C) as usize;
    Bufs {
        x: DeviceBuffer::zeros(ctx, 2 * e).unwrap(),
        one: DeviceBuffer::zeros(ctx, 1).unwrap(),
        gamma: DeviceBuffer::zeros(ctx, C as usize).unwrap(),
        h_pre: DeviceBuffer::zeros(ctx, N as usize).unwrap(),
        h_post: DeviceBuffer::zeros(ctx, N as usize).unwrap(),
        h_res: DeviceBuffer::zeros(ctx, (N * N) as usize).unwrap(),
        out: DeviceBuffer::zeros(ctx, 2 * e).unwrap(),
    }
}

const SX: [i32; 3] = [B, N, C];

#[test]
fn forward_accepts_contiguous_views() {
    let (ctx, stream) = setup();
    let plan = HyperConnectionPlan::<f32>::select(&stream, &desc(), PlanPreference::default())
        .expect("plan select");
    let mut b = bufs(&ctx);
    let args = HyperConnectionArgs {
        x_expanded: TensorRef::new(b.x.as_slice(), SX, contiguous_stride(SX)).unwrap(),
        rmsnorm_weight: TensorRef::new(b.gamma.as_slice(), [C], [1]).unwrap(),
        h_pre: TensorRef::new(b.h_pre.as_slice(), [N], [1]).unwrap(),
        h_post: TensorRef::new(b.h_post.as_slice(), [N], [1]).unwrap(),
        h_res: TensorRef::new(b.h_res.as_slice(), [N, N], [N as i64, 1]).unwrap(),
        out: TensorMut::new(b.out.as_slice_mut(), SX, contiguous_stride(SX)).unwrap(),
    };
    plan.can_implement(&args).expect("contiguous control");
}

#[test]
fn forward_refuses_a_broadcast_input() {
    let (ctx, stream) = setup();
    let plan = HyperConnectionPlan::<f32>::select(&stream, &desc(), PlanPreference::default())
        .expect("plan select");
    let mut b = bufs(&ctx);
    // One element of backing read through stride 0 on every axis: in bounds as a view, not as a dense read of B*N*C.
    let args = HyperConnectionArgs {
        x_expanded: TensorRef::new(b.one.as_slice(), SX, [0, 0, 0]).unwrap(),
        rmsnorm_weight: TensorRef::new(b.gamma.as_slice(), [C], [1]).unwrap(),
        h_pre: TensorRef::new(b.h_pre.as_slice(), [N], [1]).unwrap(),
        h_post: TensorRef::new(b.h_post.as_slice(), [N], [1]).unwrap(),
        h_res: TensorRef::new(b.h_res.as_slice(), [N, N], [N as i64, 1]).unwrap(),
        out: TensorMut::new(b.out.as_slice_mut(), SX, contiguous_stride(SX)).unwrap(),
    };
    assert!(
        refused(plan.can_implement(&args)),
        "a stride-0 x_expanded was accepted"
    );
}

#[test]
fn forward_refuses_a_strided_output() {
    let (ctx, stream) = setup();
    let plan = HyperConnectionPlan::<f32>::select(&stream, &desc(), PlanPreference::default())
        .expect("plan select");
    let mut b = bufs(&ctx);
    // Every other element of a buffer twice as long: fully in bounds as a view, but the kernel writes B*N*C dense.
    let args = HyperConnectionArgs {
        x_expanded: TensorRef::new(b.x.as_slice(), SX, contiguous_stride(SX)).unwrap(),
        rmsnorm_weight: TensorRef::new(b.gamma.as_slice(), [C], [1]).unwrap(),
        h_pre: TensorRef::new(b.h_pre.as_slice(), [N], [1]).unwrap(),
        h_post: TensorRef::new(b.h_post.as_slice(), [N], [1]).unwrap(),
        h_res: TensorRef::new(b.h_res.as_slice(), [N, N], [N as i64, 1]).unwrap(),
        out: TensorMut::new(
            b.out.as_slice_mut(),
            SX,
            [(N * C * 2) as i64, (C * 2) as i64, 2],
        )
        .unwrap(),
    };
    assert!(
        refused(plan.can_implement(&args)),
        "a stride-2 out was accepted"
    );
}

#[test]
fn forward_refuses_a_strided_weight() {
    let (ctx, stream) = setup();
    let plan = HyperConnectionPlan::<f32>::select(&stream, &desc(), PlanPreference::default())
        .expect("plan select");
    let mut b = bufs(&ctx);
    let gamma2: DeviceBuffer<bf16> = DeviceBuffer::zeros(&ctx, 2 * C as usize).unwrap();
    let args = HyperConnectionArgs {
        x_expanded: TensorRef::new(b.x.as_slice(), SX, contiguous_stride(SX)).unwrap(),
        rmsnorm_weight: TensorRef::new(gamma2.as_slice(), [C], [2]).unwrap(),
        h_pre: TensorRef::new(b.h_pre.as_slice(), [N], [1]).unwrap(),
        h_post: TensorRef::new(b.h_post.as_slice(), [N], [1]).unwrap(),
        h_res: TensorRef::new(b.h_res.as_slice(), [N, N], [N as i64, 1]).unwrap(),
        out: TensorMut::new(b.out.as_slice_mut(), SX, contiguous_stride(SX)).unwrap(),
    };
    assert!(
        refused(plan.can_implement(&args)),
        "a stride-2 rmsnorm_weight was accepted"
    );
}

/// Buffers of the dynamic-H forward, `n = 4`, `C = 16`.
struct DynBufs {
    x: DeviceBuffer<f32>,
    one: DeviceBuffer<f32>,
    gamma: DeviceBuffer<bf16>,
    phi_pre: DeviceBuffer<bf16>,
    phi_post: DeviceBuffer<bf16>,
    phi_res: DeviceBuffer<bf16>,
    b_pre: DeviceBuffer<f32>,
    b_post: DeviceBuffer<f32>,
    b_res: DeviceBuffer<f32>,
    out: DeviceBuffer<f32>,
}

fn dyn_bufs(ctx: &Context) -> DynBufs {
    let e = (B * N * C) as usize;
    let k = (N * C) as usize;
    DynBufs {
        x: DeviceBuffer::zeros(ctx, e).unwrap(),
        one: DeviceBuffer::zeros(ctx, 1).unwrap(),
        gamma: DeviceBuffer::zeros(ctx, C as usize).unwrap(),
        phi_pre: DeviceBuffer::zeros(ctx, N as usize * k).unwrap(),
        phi_post: DeviceBuffer::zeros(ctx, N as usize * k).unwrap(),
        phi_res: DeviceBuffer::zeros(ctx, (N * N) as usize * k).unwrap(),
        b_pre: DeviceBuffer::zeros(ctx, N as usize).unwrap(),
        b_post: DeviceBuffer::zeros(ctx, N as usize).unwrap(),
        b_res: DeviceBuffer::zeros(ctx, (N * N) as usize).unwrap(),
        out: DeviceBuffer::zeros(ctx, e).unwrap(),
    }
}

fn dyn_plan(stream: &Stream) -> HyperConnectionDynamicPlan {
    HyperConnectionDynamicPlan::select(
        stream,
        &HyperConnectionDynamicDescriptor {
            batch: B,
            hidden_dim: C,
            n_streams: N,
            sinkhorn_iters: 20,
            eps: 1e-5,
        },
        PlanPreference::default(),
    )
    .expect("dynamic plan select")
}

fn dyn_args<'a>(
    b: &'a mut DynBufs,
    broadcast_x: bool,
    broadcast_phi_pre: bool,
) -> HyperConnectionDynamicArgs<'a> {
    let k = N * C;
    let x = if broadcast_x {
        TensorRef::new(b.one.as_slice(), SX, [0, 0, 0]).unwrap()
    } else {
        TensorRef::new(b.x.as_slice(), SX, contiguous_stride(SX)).unwrap()
    };
    let phi_pre = if broadcast_phi_pre {
        // A single bf16 row repeated: `stride[0] = 0`.
        TensorRef::new(b.phi_pre.as_slice(), [N, k], [0, 1]).unwrap()
    } else {
        TensorRef::new(b.phi_pre.as_slice(), [N, k], [k as i64, 1]).unwrap()
    };
    HyperConnectionDynamicArgs {
        x_expanded: x,
        rmsnorm_weight: TensorRef::new(b.gamma.as_slice(), [C], [1]).unwrap(),
        phi_pre,
        phi_post: TensorRef::new(b.phi_post.as_slice(), [N, k], [k as i64, 1]).unwrap(),
        phi_res: TensorRef::new(b.phi_res.as_slice(), [N * N, k], [k as i64, 1]).unwrap(),
        b_pre: TensorRef::new(b.b_pre.as_slice(), [N], [1]).unwrap(),
        b_post: TensorRef::new(b.b_post.as_slice(), [N], [1]).unwrap(),
        b_res: TensorRef::new(b.b_res.as_slice(), [N, N], [N as i64, 1]).unwrap(),
        alpha_pre: 0.01,
        alpha_post: 0.01,
        alpha_res: 0.01,
        out: TensorMut::new(b.out.as_slice_mut(), SX, contiguous_stride(SX)).unwrap(),
    }
}

#[test]
fn dynamic_accepts_contiguous_views() {
    let (ctx, stream) = setup();
    let plan = dyn_plan(&stream);
    let mut b = dyn_bufs(&ctx);
    plan.can_implement(&dyn_args(&mut b, false, false))
        .expect("contiguous control");
}

#[test]
fn dynamic_refuses_a_broadcast_input() {
    let (ctx, stream) = setup();
    let plan = dyn_plan(&stream);
    let mut b = dyn_bufs(&ctx);
    assert!(
        refused(plan.can_implement(&dyn_args(&mut b, true, false))),
        "a stride-0 x_expanded was accepted"
    );
}

#[test]
fn dynamic_refuses_a_broadcast_projection() {
    let (ctx, stream) = setup();
    let plan = dyn_plan(&stream);
    let mut b = dyn_bufs(&ctx);
    assert!(
        refused(plan.can_implement(&dyn_args(&mut b, false, true))),
        "a stride-0 phi_pre was accepted"
    );
}

/// `run_backward` has no separate `can_implement`; it checks the views before it launches.
#[test]
fn backward_refuses_a_broadcast_gradient() {
    let (ctx, stream) = setup();
    let plan =
        HyperConnectionPlan::<f32>::select_training(&stream, &desc(), PlanPreference::default())
            .expect("select_training");
    let one: DeviceBuffer<f32> = DeviceBuffer::zeros(&ctx, 1).unwrap();
    let e = (B * N * C) as usize;
    let mut dx: DeviceBuffer<f32> = DeviceBuffer::zeros(&ctx, e).unwrap();
    let mut dg: DeviceBuffer<f32> = DeviceBuffer::zeros(&ctx, C as usize).unwrap();
    let mut dpre: DeviceBuffer<f32> = DeviceBuffer::zeros(&ctx, N as usize).unwrap();
    let mut dpost: DeviceBuffer<f32> = DeviceBuffer::zeros(&ctx, N as usize).unwrap();
    let mut dres: DeviceBuffer<f32> = DeviceBuffer::zeros(&ctx, (N * N) as usize).unwrap();
    let r = plan.run_backward(
        &stream,
        HyperConnectionBackwardArgs {
            d_out: TensorRef::new(one.as_slice(), SX, [0, 0, 0]).unwrap(),
            d_x_expanded: TensorMut::new(dx.as_slice_mut(), SX, contiguous_stride(SX)).unwrap(),
            d_rmsnorm_weight: TensorMut::new(dg.as_slice_mut(), [C], [1]).unwrap(),
            d_h_pre: TensorMut::new(dpre.as_slice_mut(), [N], [1]).unwrap(),
            d_h_post: TensorMut::new(dpost.as_slice_mut(), [N], [1]).unwrap(),
            d_h_res: TensorMut::new(dres.as_slice_mut(), [N, N], [N as i64, 1]).unwrap(),
        },
    );
    assert!(refused(r), "a stride-0 d_out was accepted");
}
