// SPDX-License-Identifier: MIT OR Apache-2.0
//! Real-GPU test of `HyperConnectionDynamicPlan` (ROADMAP SA-31): the dynamic-H forward against an f64 reference written from the
//! formula in the module docs, over two shapes, plus bit-stability across launches and the reference's own sensitivity to the
//! three scales (so a kernel that ignored `phi` or an `alpha` could not pass). Gated behind `device-tests` and the `mhc` feature.

#![cfg(feature = "mhc")]
#![cfg(feature = "device-tests")]

use baracuda_driver::{Context, Device, DeviceBuffer, Stream, init};
use baracuda_kernels::{
    HyperConnectionDynamicArgs, HyperConnectionDynamicDescriptor, HyperConnectionDynamicPlan,
    PlanPreference, TensorMut, TensorRef, contiguous_stride,
};
use half::bf16;

const SINKHORN_ITERS: i32 = 20;
const EPS: f32 = 1e-5;

fn setup() -> (Context, Stream) {
    init().expect("driver init");
    let ctx = Context::new(&Device::get(0).expect("device 0")).expect("context");
    let stream = Stream::new(&ctx).expect("stream");
    (ctx, stream)
}

#[derive(Clone, Copy, Debug)]
struct Case {
    b: usize,
    n: usize,
    c: usize,
}

struct Data {
    x: Vec<f32>,
    gamma: Vec<bf16>,
    phi_pre: Vec<bf16>,
    phi_post: Vec<bf16>,
    phi_res: Vec<bf16>,
    b_pre: Vec<f32>,
    b_post: Vec<f32>,
    b_res: Vec<f32>,
    alphas: [f32; 3],
}

fn wave(i: usize, scale: f32, phase: f32) -> f32 {
    ((i as f32) * 0.37 + phase).sin() * scale
}

fn data(k: Case, alphas: [f32; 3]) -> Data {
    let nc = k.n * k.c;
    Data {
        x: (0..k.b * nc)
            .map(|i| wave(i, 0.4, 0.3) + 0.05 * (i % 7) as f32 - 0.1)
            .collect(),
        gamma: (0..k.c)
            .map(|i| bf16::from_f32(0.9 + wave(i, 0.2, 1.1)))
            .collect(),
        phi_pre: (0..k.n * nc)
            .map(|i| bf16::from_f32(wave(i, 0.08, 0.7)))
            .collect(),
        phi_post: (0..k.n * nc)
            .map(|i| bf16::from_f32(wave(i, 0.08, 2.3)))
            .collect(),
        phi_res: (0..k.n * k.n * nc)
            .map(|i| bf16::from_f32(wave(i, 0.08, 4.1)))
            .collect(),
        b_pre: (0..k.n).map(|i| 0.1 * i as f32 - 0.15).collect(),
        b_post: (0..k.n).map(|i| 0.2 * i as f32 - 0.3).collect(),
        b_res: (0..k.n * k.n)
            .map(|i| if i % (k.n + 1) == 0 { 0.05 } else { 0.0 })
            .collect(),
        alphas,
    }
}

/// The vendored `fast_exp`: the argument is clamped to 20 before `exp` (an overflow guard). Every activation goes through it, so
/// a logit above 20 saturates; the projections here are large enough to reach it at the higher alphas.
fn fast_exp(v: f64) -> f64 {
    v.min(20.0).exp()
}

fn sigmoid(v: f64) -> f64 {
    1.0 / (1.0 + fast_exp(-v))
}

fn sinkhorn(m: &mut [f64], n: usize, iters: i32, eps: f64) {
    for _ in 0..iters {
        for r in 0..n {
            let s: f64 = (0..n).map(|c| m[r * n + c]).sum();
            if s > eps {
                (0..n).for_each(|c| m[r * n + c] /= s);
            }
        }
        for c in 0..n {
            let s: f64 = (0..n).map(|r| m[r * n + c]).sum();
            if s > eps {
                (0..n).for_each(|r| m[r * n + c] /= s);
            }
        }
    }
}

/// The module-doc formula in f64, with the one rounding the kernel does on purpose: `x` goes through bf16 for the projection.
fn reference(k: Case, d: &Data) -> Vec<f64> {
    let (nc, n) = (k.n * k.c, k.n);
    let phi = |rows: usize, which: &[bf16], r: usize, j: usize| -> f64 {
        let _ = rows;
        f64::from(which[r * nc + j].to_f32())
    };
    let mut out = vec![0.0; k.b * nc];
    for b in 0..k.b {
        let xb: Vec<f64> = (0..nc)
            .map(|j| f64::from(bf16::from_f32(d.x[b * nc + j]).to_f32()))
            .collect();
        let rms = (xb.iter().map(|v| v * v).sum::<f64>() / nc as f64 + f64::from(EPS)).sqrt();
        let dot = |w: &[bf16], r: usize| -> f64 {
            (0..nc).map(|j| xb[j] * phi(0, w, r, j)).sum::<f64>() / rms
        };
        let h_pre: Vec<f64> = (0..n)
            .map(|i| sigmoid(f64::from(d.alphas[0]) * dot(&d.phi_pre, i) + f64::from(d.b_pre[i])))
            .collect();
        let h_post: Vec<f64> = (0..n)
            .map(|i| {
                2.0 * sigmoid(f64::from(d.alphas[1]) * dot(&d.phi_post, i) + f64::from(d.b_post[i]))
            })
            .collect();
        let mut m: Vec<f64> = (0..n * n)
            .map(|i| fast_exp(f64::from(d.alphas[2]) * dot(&d.phi_res, i) + f64::from(d.b_res[i])))
            .collect();
        sinkhorn(&mut m, n, SINKHORN_ITERS, f64::from(EPS));
        let x = |i: usize, c: usize| f64::from(d.x[(b * n + i) * k.c + c]);
        let agg: Vec<f64> = (0..k.c)
            .map(|c| (0..n).map(|i| h_pre[i] * x(i, c)).sum())
            .collect();
        let inv =
            1.0 / (agg.iter().map(|v| v * v).sum::<f64>() / k.c as f64 + f64::from(EPS)).sqrt();
        for i in 0..n {
            for c in 0..k.c {
                let mix: f64 = (0..n).map(|j| m[i * n + j] * x(j, c)).sum();
                out[(b * n + i) * k.c + c] =
                    mix + h_post[i] * agg[c] * inv * f64::from(d.gamma[c].to_f32());
            }
        }
    }
    out
}

fn run(
    ctx: &Context,
    stream: &Stream,
    plan: &mut HyperConnectionDynamicPlan,
    k: Case,
    d: &Data,
) -> Vec<f32> {
    let nc = k.n * k.c;
    let up = |v: &[f32]| DeviceBuffer::from_slice(ctx, v).expect("upload");
    let upb = |v: &[bf16]| DeviceBuffer::from_slice(ctx, v).expect("upload");
    let (dx, dg) = (up(&d.x), upb(&d.gamma));
    let (dpp, dpq, dpr) = (upb(&d.phi_pre), upb(&d.phi_post), upb(&d.phi_res));
    let (dbp, dbq, dbr) = (up(&d.b_pre), up(&d.b_post), up(&d.b_res));
    let mut dout: DeviceBuffer<f32> = DeviceBuffer::zeros(ctx, k.b * nc).expect("alloc");
    let (b, n, c) = (k.b as i32, k.n as i32, k.c as i32);
    let (sx, sg, sphi, sres, sb, sbr) = ([b, n, c], [c], [n, n * c], [n * n, n * c], [n], [n, n]);
    plan.run(
        stream,
        HyperConnectionDynamicArgs {
            x_expanded: TensorRef::new(dx.as_slice(), sx, contiguous_stride(sx)).unwrap(),
            rmsnorm_weight: TensorRef::new(dg.as_slice(), sg, contiguous_stride(sg)).unwrap(),
            phi_pre: TensorRef::new(dpp.as_slice(), sphi, contiguous_stride(sphi)).unwrap(),
            phi_post: TensorRef::new(dpq.as_slice(), sphi, contiguous_stride(sphi)).unwrap(),
            phi_res: TensorRef::new(dpr.as_slice(), sres, contiguous_stride(sres)).unwrap(),
            b_pre: TensorRef::new(dbp.as_slice(), sb, contiguous_stride(sb)).unwrap(),
            b_post: TensorRef::new(dbq.as_slice(), sb, contiguous_stride(sb)).unwrap(),
            b_res: TensorRef::new(dbr.as_slice(), sbr, contiguous_stride(sbr)).unwrap(),
            alpha_pre: d.alphas[0],
            alpha_post: d.alphas[1],
            alpha_res: d.alphas[2],
            out: TensorMut::new(dout.as_slice_mut(), sx, contiguous_stride(sx)).unwrap(),
        },
    )
    .expect("plan run");
    stream.synchronize().expect("sync");
    let mut out = vec![0f32; k.b * nc];
    dout.copy_to_host(&mut out).expect("download");
    out
}

fn plan(stream: &Stream, k: Case) -> HyperConnectionDynamicPlan {
    HyperConnectionDynamicPlan::select(
        stream,
        &HyperConnectionDynamicDescriptor {
            batch: k.b as i32,
            hidden_dim: k.c as i32,
            n_streams: k.n as i32,
            sinkhorn_iters: SINKHORN_ITERS,
            eps: EPS,
        },
        PlanPreference::default(),
    )
    .expect("plan select")
}

fn assert_close(got: &[f32], want: &[f64], what: &str) {
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (f64::from(*g) - w).abs() < 5e-4 * w.abs().max(1.0),
            "{what} @ {i}: got {g}, want {w}"
        );
    }
}

#[test]
fn dynamic_h_forward_matches_the_f64_reference() {
    let (ctx, stream) = setup();
    for k in [Case { b: 2, n: 4, c: 64 }, Case { b: 3, n: 2, c: 24 }] {
        let d = data(k, [0.5, 0.7, 0.9]);
        let mut p = plan(&stream, k);
        let got = run(&ctx, &stream, &mut p, k, &d);
        assert_close(&got, &reference(k, &d), &format!("{k:?}"));
    }
}

#[test]
fn the_output_depends_on_phi_and_each_scale_and_is_bit_stable() {
    let (ctx, stream) = setup();
    let k = Case { b: 2, n: 4, c: 64 };
    let base = data(k, [0.5, 0.7, 0.9]);
    let mut p = plan(&stream, k);
    let first = run(&ctx, &stream, &mut p, k, &base);
    let again = run(&ctx, &stream, &mut p, k, &base);
    assert_eq!(first, again, "two launches on one handle differ");
    // Each change must move both the kernel and the reference, and they must still agree.
    for (what, change) in [
        ("alpha_pre", [1.5, 0.7, 0.9]),
        ("alpha_post", [0.5, 2.0, 0.9]),
        ("alpha_res", [0.5, 0.7, 3.0]),
    ] {
        let d = data(k, change);
        let got = run(&ctx, &stream, &mut p, k, &d);
        assert_ne!(got, first, "{what} changed nothing in the kernel output");
        assert_close(&got, &reference(k, &d), what);
    }
    let mut zero_phi = data(k, [0.5, 0.7, 0.9]);
    zero_phi.phi_pre.iter_mut().for_each(|v| *v = bf16::ZERO);
    zero_phi.phi_post.iter_mut().for_each(|v| *v = bf16::ZERO);
    zero_phi.phi_res.iter_mut().for_each(|v| *v = bf16::ZERO);
    let got = run(&ctx, &stream, &mut p, k, &zero_phi);
    assert_ne!(got, first, "phi changed nothing in the kernel output");
    assert_close(&got, &reference(k, &zero_phi), "phi = 0");
}
