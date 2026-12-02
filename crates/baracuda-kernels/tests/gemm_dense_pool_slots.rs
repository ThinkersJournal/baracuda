// SPDX-License-Identifier: MIT OR Apache-2.0
//! A destroyed context's slot in the dense-GEMM handle pool is given back when the context is dropped through `baracuda_driver::Context`.
//!
//! The pool has 8 slots keyed by context id. Before this change a slot stayed claimed for the life of the process, so after 8 distinct
//! contexts every further context took the slow create/destroy path (and its captured GEMMs were refused). Now:
//! - 10 sequential contexts, one GEMM each, each dropped, claim and give back the same slot: claimed stays at most 1, no overflow;
//! - a context that never ran a GEMM claims nothing, and dropping it changes nothing;
//! - LIVE contexts keep their slots: with 8 alive the 9th context takes the slow path (one overflow), and its captured GEMM is refused;
//!   dropping one live context frees its slot for the next context;
//! - two threads creating, using and dropping contexts concurrently finish (a watchdog turns a hang into a failing exit code).
//!
//! The release is lock-free (atomics only), so "a drop while the pool is being claimed" is exercised by the two-thread loop, not by holding a
//! lock. A `Context` is destroyed once, by type (its destructor runs on the last `Arc`), so a double release cannot happen.
//!
//! The ONLY test in its process (the pool is process-global). Run through `gpu-run`:
//! `cargo gpu-test -p baracuda-kernels --features device-tests --test gemm_dense_pool_slots -- --nocapture`.
#![cfg(feature = "device-tests")]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use baracuda_driver::{CaptureMode, Context, Device, DeviceBuffer, Stream, init};
use baracuda_kernels::ScalarType;
use baracuda_kernels::gemm::{
    dense_gemm_pool_overflows, dense_gemm_pool_reclaimed, dense_gemm_pool_slots,
    dense_gemm_pool_slots_claimed,
};
use baracuda_kernels::{
    DenseGemmArgs, DenseGemmDescriptor, DenseGemmLayout, DenseGemmPlan, Error, MatrixMut,
    MatrixRef, PlanPreference, Workspace,
};

const M: usize = 4;

struct Ctx {
    ctx: Context,
    stream: Stream,
    a: DeviceBuffer<f32>,
    b: DeviceBuffer<f32>,
    d: DeviceBuffer<f32>,
    plan: DenseGemmPlan<f32>,
}

fn fresh() -> Ctx {
    let device = Device::get(0).expect("device 0");
    let ctx = Context::new(&device).expect("context");
    let stream = Stream::new(&ctx).expect("stream");
    let host = vec![1.0f32; M * M];
    let a = DeviceBuffer::from_slice(&ctx, &host).expect("A");
    let b = DeviceBuffer::from_slice(&ctx, &host).expect("B");
    let d: DeviceBuffer<f32> = DeviceBuffer::zeros(&ctx, M * M).expect("D");
    let desc = DenseGemmDescriptor {
        m: M as i32,
        n: M as i32,
        k: M as i32,
        batch: 1,
        layout: DenseGemmLayout::Rrr,
    };
    let plan =
        DenseGemmPlan::<f32>::select(&stream, &desc, PlanPreference::default()).expect("plan");
    Ctx {
        ctx,
        stream,
        a,
        b,
        d,
        plan,
    }
}

fn gemm(c: &mut Ctx, on: &Stream) -> baracuda_kernels::Result<()> {
    let args = DenseGemmArgs::<f32> {
        a: MatrixRef::new(c.a.as_slice(), M as i32, M as i32, M as i64).unwrap(),
        stride_a: 0,
        b: MatrixRef::new(c.b.as_slice(), M as i32, M as i32, M as i64).unwrap(),
        stride_b: 0,
        d: MatrixMut::new(c.d.as_slice_mut(), M as i32, M as i32, M as i64).unwrap(),
        stride_d: 0,
        alpha: <f32 as ScalarType>::ONE,
        beta: <f32 as ScalarType>::ZERO,
    };
    c.plan.run(on, Workspace::None, args)
}

fn eager_gemm(c: &mut Ctx) {
    let s = c.stream.clone();
    gemm(c, &s).expect("eager GEMM");
    c.stream.synchronize().expect("sync");
}

fn counters() -> (usize, u64, u64) {
    (
        dense_gemm_pool_slots_claimed(),
        dense_gemm_pool_overflows(),
        dense_gemm_pool_reclaimed(),
    )
}

#[test]
fn slots_are_reclaimed_when_a_context_is_dropped_and_live_contexts_keep_theirs() {
    init().expect("driver init");
    assert_eq!(
        dense_gemm_pool_slots(),
        8,
        "the pool size this test is written against"
    );
    assert_eq!(counters(), (0, 0, 0), "control: a fresh process");

    // Phase 1: 10 sequential contexts, one GEMM each, each dropped.
    for i in 1..=10u64 {
        let mut c = fresh();
        eager_gemm(&mut c);
        assert_eq!(
            dense_gemm_pool_slots_claimed(),
            1,
            "context {i} holds exactly one slot while alive"
        );
        drop(c);
        assert_eq!(
            dense_gemm_pool_slots_claimed(),
            0,
            "context {i}'s slot is given back when it is dropped"
        );
        assert_eq!(dense_gemm_pool_reclaimed(), i);
    }
    assert_eq!(
        dense_gemm_pool_overflows(),
        0,
        "no context took the slow path"
    );

    // Phase 2: a context that never ran a GEMM claims nothing; dropping it changes nothing.
    let before = counters();
    let c = fresh();
    assert_eq!(counters(), before);
    drop(c);
    assert_eq!(
        counters(),
        before,
        "dropping a context that never claimed a slot has no effect"
    );

    // Phase 3: live contexts keep their slots.
    let mut live: Vec<Ctx> = Vec::new();
    for _ in 0..8 {
        let mut c = fresh();
        eager_gemm(&mut c);
        live.push(c);
    }
    assert_eq!(dense_gemm_pool_slots_claimed(), 8);
    assert_eq!(dense_gemm_pool_overflows(), 0);
    let reclaimed_before = dense_gemm_pool_reclaimed();
    let mut ninth = fresh();
    eager_gemm(&mut ninth);
    assert_eq!(
        dense_gemm_pool_overflows(),
        1,
        "the ninth live context takes the slow path"
    );
    assert_eq!(
        dense_gemm_pool_reclaimed(),
        reclaimed_before,
        "no live context's slot was reclaimed"
    );
    assert_eq!(dense_gemm_pool_slots_claimed(), 8);
    let out = std::cell::RefCell::new(None);
    let ninth_stream = ninth.stream.clone();
    let _ = ninth_stream.capture(CaptureMode::ThreadLocal, |s| {
        *out.borrow_mut() = Some(gemm(&mut ninth, s));
        Ok(())
    });
    assert!(
        matches!(
            out.into_inner().expect("the capture closure ran"),
            Err(Error::Unsupported(_))
        ),
        "a GEMM captured on a context without a slot is refused with Error::Unsupported"
    );
    drop(ninth);
    // Dropping one live context frees its slot, and the next context uses it.
    drop(live.pop());
    assert_eq!(dense_gemm_pool_slots_claimed(), 7);
    assert_eq!(dense_gemm_pool_reclaimed(), reclaimed_before + 1);
    let mut tenth = fresh();
    eager_gemm(&mut tenth);
    assert_eq!(
        dense_gemm_pool_slots_claimed(),
        8,
        "the freed slot was reused"
    );
    assert_eq!(
        dense_gemm_pool_overflows(),
        1,
        "the tenth context did not take the slow path"
    );
    drop(tenth);
    drop(live);
    assert_eq!(dense_gemm_pool_slots_claimed(), 0);

    // Phase 5: clones. The slot is given back when the LAST clone of the context drops (a `Stream`, buffers and an engine thread each hold
    // one), not the first, and it does not matter which thread drops last.
    for _ in 0..3 {
        let mut c = fresh();
        eager_gemm(&mut c);
        let before = dense_gemm_pool_reclaimed();
        let clone = c.ctx.clone();
        drop(c); // the original handle, the stream and the buffers go; one clone is left
        assert_eq!(
            dense_gemm_pool_slots_claimed(),
            1,
            "a live clone keeps the slot"
        );
        assert_eq!(dense_gemm_pool_reclaimed(), before);
        std::thread::spawn(move || drop(clone))
            .join()
            .expect("drop on another thread");
        assert_eq!(
            dense_gemm_pool_slots_claimed(),
            0,
            "the last drop, on a different thread, gives the slot back"
        );
        assert_eq!(dense_gemm_pool_reclaimed(), before + 1);
    }

    // Phase 4: two threads creating, using and dropping contexts concurrently (40 loops each) finish; a watchdog turns a hang into a failure.
    let finished = Arc::new(AtomicBool::new(false));
    let dog = {
        let finished = finished.clone();
        std::thread::spawn(move || {
            for _ in 0..240 {
                std::thread::sleep(std::time::Duration::from_millis(500));
                if finished.load(Ordering::SeqCst) {
                    return;
                }
            }
            eprintln!("watchdog: the concurrent drop/claim loop did not finish in 120 s");
            std::process::exit(7);
        })
    };
    let overflows_before = dense_gemm_pool_overflows();
    let workers: Vec<_> = (0..2)
        .map(|_| {
            std::thread::spawn(|| {
                for _ in 0..40 {
                    let mut c = fresh();
                    eager_gemm(&mut c);
                    drop(c);
                }
            })
        })
        .collect();
    for w in workers {
        w.join().expect("worker finished");
    }
    finished.store(true, Ordering::SeqCst);
    dog.join().expect("watchdog finished");
    assert_eq!(
        dense_gemm_pool_slots_claimed(),
        0,
        "every slot was given back"
    );
    assert_eq!(
        dense_gemm_pool_overflows(),
        overflows_before,
        "two live contexts never need the slow path"
    );
}
