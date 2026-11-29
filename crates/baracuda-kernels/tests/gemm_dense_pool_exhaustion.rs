// SPDX-License-Identifier: MIT OR Apache-2.0
//! The dense-GEMM handle pool has 8 slots and a slot is never released: after 8 distinct contexts every further context takes the slow
//! create/destroy path, and a GEMM captured on such a context cannot have a pooled handle. This test pins what happens TODAY (the
//! occupancy counters, the overflow counter, and the typed refusal inside a capture instead of the access violation Fuel's exe hit when
//! `cublasCreate_v2` ran inside the capture). When a slot is released with its context, the "9th context" assertions flip (pooled, no
//! overflow): that change is its own red-first test.
//!
//! The ONLY test in its process (the pool is process-global). Run through `gpu-run`:
//! `cargo gpu-test -p baracuda-kernels --features device-tests --test gemm_dense_pool_exhaustion -- --nocapture`.
#![cfg(feature = "device-tests")]

use baracuda_driver::{CaptureMode, Context, Device, DeviceBuffer, Stream, init};
use baracuda_kernels::Error;
use baracuda_kernels::ScalarType;
use baracuda_kernels::gemm::{
    dense_gemm_pool_overflows, dense_gemm_pool_slots, dense_gemm_pool_slots_claimed,
};
use baracuda_kernels::{
    DenseGemmArgs, DenseGemmDescriptor, DenseGemmLayout, DenseGemmPlan, MatrixMut, MatrixRef,
    PlanPreference, Workspace,
};

const M: usize = 4;

fn gemm(
    plan: &DenseGemmPlan<f32>,
    stream: &Stream,
    a: &DeviceBuffer<f32>,
    b: &DeviceBuffer<f32>,
    d: &mut DeviceBuffer<f32>,
) -> baracuda_kernels::Result<()> {
    let args = DenseGemmArgs::<f32> {
        a: MatrixRef::new(a.as_slice(), M as i32, M as i32, M as i64).unwrap(),
        stride_a: 0,
        b: MatrixRef::new(b.as_slice(), M as i32, M as i32, M as i64).unwrap(),
        stride_b: 0,
        d: MatrixMut::new(d.as_slice_mut(), M as i32, M as i32, M as i64).unwrap(),
        stride_d: 0,
        alpha: <f32 as ScalarType>::ONE,
        beta: <f32 as ScalarType>::ZERO,
    };
    plan.run(stream, Workspace::None, args)
}

/// One fresh context: upload, run one eager GEMM, return the context and stream to the caller (drop them to destroy the context).
fn one_context_one_gemm() -> (Context, Stream) {
    let device = Device::get(0).expect("device 0");
    let ctx = Context::new(&device).expect("context");
    let stream = Stream::new(&ctx).expect("stream");
    let host = vec![1.0f32; M * M];
    let a = DeviceBuffer::from_slice(&ctx, &host).expect("A");
    let b = DeviceBuffer::from_slice(&ctx, &host).expect("B");
    let mut d: DeviceBuffer<f32> = DeviceBuffer::zeros(&ctx, M * M).expect("D");
    let desc = DenseGemmDescriptor {
        m: M as i32,
        n: M as i32,
        k: M as i32,
        batch: 1,
        layout: DenseGemmLayout::Rrr,
    };
    let plan =
        DenseGemmPlan::<f32>::select(&stream, &desc, PlanPreference::default()).expect("plan");
    gemm(&plan, &stream, &a, &b, &mut d).expect("eager GEMM");
    stream.synchronize().expect("sync");
    (ctx, stream)
}

#[test]
fn nine_contexts_overflow_the_pool_and_a_capture_on_the_ninth_is_refused_not_a_crash() {
    init().expect("driver init");
    let slots = dense_gemm_pool_slots();
    assert_eq!(slots, 8, "the pool size this test is written against");
    assert_eq!(
        (dense_gemm_pool_slots_claimed(), dense_gemm_pool_overflows()),
        (0, 0)
    );

    // Eight contexts, one GEMM each, each destroyed after its GEMM: each claims a slot that is never released.
    for i in 1..=slots {
        let (ctx, stream) = one_context_one_gemm();
        drop(stream);
        drop(ctx);
        assert_eq!(
            dense_gemm_pool_slots_claimed(),
            i,
            "context {i} claimed a slot"
        );
    }
    assert_eq!(
        dense_gemm_pool_overflows(),
        0,
        "control: eight contexts all pooled"
    );

    // The ninth: its eager GEMM works (transient create/destroy: one overflow) but nothing is parked for it.
    let device = Device::get(0).expect("device 0");
    let ctx = Context::new(&device).expect("ninth context");
    let stream = Stream::new(&ctx).expect("stream");
    let host = vec![1.0f32; M * M];
    let a = DeviceBuffer::from_slice(&ctx, &host).expect("A");
    let b = DeviceBuffer::from_slice(&ctx, &host).expect("B");
    let mut d: DeviceBuffer<f32> = DeviceBuffer::zeros(&ctx, M * M).expect("D");
    let desc = DenseGemmDescriptor {
        m: M as i32,
        n: M as i32,
        k: M as i32,
        batch: 1,
        layout: DenseGemmLayout::Rrr,
    };
    let plan =
        DenseGemmPlan::<f32>::select(&stream, &desc, PlanPreference::default()).expect("plan");
    gemm(&plan, &stream, &a, &b, &mut d)
        .expect("the ninth context's eager GEMM works (transient handle)");
    stream.synchronize().expect("sync");
    assert_eq!(
        dense_gemm_pool_slots_claimed(),
        slots,
        "no slot left for the ninth context"
    );
    assert_eq!(
        dense_gemm_pool_overflows(),
        1,
        "the ninth context's handle was created and destroyed (one wasted pair)"
    );

    // Warming cannot help a context with no slot: typed, and it counts as another overflow.
    assert!(matches!(
        baracuda_kernels::gemm::warm_dense_gemm_handle(),
        Err(Error::Unsupported(_))
    ));

    // The capture on the ninth: a pool miss inside a capture is refused, typed. (Before: cublasCreate_v2 inside the capture.)
    let outcome = std::cell::RefCell::new(None);
    let _ = stream.capture(CaptureMode::ThreadLocal, |s| {
        *outcome.borrow_mut() = Some(gemm(&plan, s, &a, &b, &mut d));
        Ok(())
    });
    assert!(
        matches!(
            outcome.into_inner().expect("the capture closure ran"),
            Err(Error::Unsupported(_))
        ),
        "a GEMM captured on a context past the pool must be refused with Error::Unsupported"
    );
}
