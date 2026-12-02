// SPDX-License-Identifier: MIT OR Apache-2.0
//! Places the dense-GEMM handle pool's threshold for a captured GEMM: N contexts kept ALIVE with one eager GEMM each, then a final context
//! that runs one eager GEMM (the warm pass: it parks a handle when a pool slot is free) and captures the same GEMM. The pool has 8 slots
//! and a live context holds one, so: `n <= 7` the final context gets a slot (the capture finds a pooled handle and runs); `n >= 8` it
//! does not (its handle is transient) and the capture is REFUSED with `Error::Unsupported`. (A DROPPED context gives its slot back; that is
//! `gemm_dense_pool_slots`.)
//!
//! `BARACUDA_PRIOR_CTX=<n>` runs one `n` in this process; unset, the test runs n = 7, 8, 9 each in its own child process. It prints the capture
//! result first.
#![cfg(feature = "device-tests")]

use baracuda_driver::{CaptureMode, Context, Device, DeviceBuffer, Stream, init};
use baracuda_kernels::Error;
use baracuda_kernels::ScalarType;
use baracuda_kernels::{
    DenseGemmArgs, DenseGemmDescriptor, DenseGemmLayout, DenseGemmPlan, MatrixMut, MatrixRef,
    PlanPreference, Workspace,
};

const M: usize = 4;
const POOL_SLOTS: usize = 8;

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

const TEST_NAME: &str =
    "a_capture_after_n_prior_contexts_is_pooled_below_the_pool_size_and_refused_at_or_above_it";

#[test]
fn a_capture_after_n_prior_contexts_is_pooled_below_the_pool_size_and_refused_at_or_above_it() {
    match std::env::var("BARACUDA_PRIOR_CTX") {
        Ok(v) => run_threshold(v.parse().expect("BARACUDA_PRIOR_CTX is a number")),
        // No `n` given (the CI device job): run this same test once per `n` in its own child process, so each `n` starts with a fresh pool.
        Err(_) => {
            let exe = std::env::current_exe().expect("current exe");
            for n in [POOL_SLOTS - 1, POOL_SLOTS, POOL_SLOTS + 1] {
                let out = std::process::Command::new(&exe)
                    .args(["--exact", TEST_NAME, "--nocapture", "--test-threads=1"])
                    .env("BARACUDA_PRIOR_CTX", n.to_string())
                    .output()
                    .expect("spawn child");
                assert!(
                    out.status.success(),
                    "prior={n} child failed ({:?})
{}
{}",
                    out.status,
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr)
                );
            }
        }
    }
}

fn run_threshold(prior: usize) {
    init().expect("driver init");
    // The prior contexts stay ALIVE: a dropped context gives its slot back, so only live ones occupy the pool.
    let mut live = Vec::new();
    for _ in 0..prior {
        let mut c = fresh();
        gemm(&c.plan, &c.stream, &c.a, &c.b, &mut c.d).expect("prior context eager GEMM");
        c.stream.synchronize().expect("sync");
        live.push(c);
    }
    let mut c = fresh();
    // The warm pass of Fuel's capture_decode: an eager GEMM first (parks a handle when a slot is free).
    gemm(&c.plan, &c.stream, &c.a, &c.b, &mut c.d).expect("final context eager GEMM");
    c.stream.synchronize().expect("sync");
    println!("STEP: prior={prior}: capturing a GEMM on the next context");
    let out = std::cell::RefCell::new(None);
    let _ = c.stream.capture(CaptureMode::ThreadLocal, |s| {
        *out.borrow_mut() = Some(gemm(&c.plan, s, &c.a, &c.b, &mut c.d));
        Ok(())
    });
    let r = out.into_inner().expect("the capture closure ran");
    println!("CAPTURE-RESULT: prior={prior} capture={r:?}");
    drop(c.ctx);
    drop(live);
    if prior < POOL_SLOTS {
        r.expect("with a free pool slot the captured GEMM finds its pooled handle and runs");
    } else {
        assert!(
            matches!(r, Err(Error::Unsupported(_))),
            "past the pool a captured GEMM must be refused with Error::Unsupported, got {r:?}"
        );
    }
}
