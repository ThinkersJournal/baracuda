// SPDX-License-Identifier: MIT OR Apache-2.0
//! A SAFE dense-GEMM call inside `Stream::capture` with a COLD cuBLAS handle pool must never crash the process (the facade used to call
//! `cublasCreate_v2` inside the capture, which died with an access violation inside the driver's critical-section chain: found through
//! Fuel's llama test, reproduced 5/5 as a whole exe and 0/10 alone; the cause was a hypothesis until this test turned it into a typed error).
//!
//! This binary is deliberately the ONLY test in its process: the handle pool is process-global, and the cold state is the point.
//!
//! Run through `gpu-run`: `cargo gpu-test -p baracuda-kernels --features device-tests --test gemm_dense_cold_capture -- --nocapture`.
#![cfg(feature = "device-tests")]

use baracuda_driver::{CaptureMode, Context, Device, DeviceBuffer, Stream, init};
use baracuda_kernels::Error;
use baracuda_kernels::ScalarType;
use baracuda_kernels::{
    DenseGemmArgs, DenseGemmDescriptor, DenseGemmLayout, DenseGemmPlan, MatrixMut, MatrixRef,
    PlanPreference, Workspace,
};

const M: usize = 8;
const N: usize = 8;
const K: usize = 8;

fn run_gemm(
    plan: &DenseGemmPlan<f32>,
    stream: &Stream,
    a: &DeviceBuffer<f32>,
    b: &DeviceBuffer<f32>,
    d: &mut DeviceBuffer<f32>,
) -> baracuda_kernels::Result<()> {
    let args = DenseGemmArgs::<f32> {
        a: MatrixRef::new(a.as_slice(), M as i32, K as i32, K as i64).unwrap(),
        stride_a: 0,
        b: MatrixRef::new(b.as_slice(), K as i32, N as i32, N as i64).unwrap(),
        stride_b: 0,
        d: MatrixMut::new(d.as_slice_mut(), M as i32, N as i32, N as i64).unwrap(),
        stride_d: 0,
        alpha: <f32 as ScalarType>::ONE,
        beta: <f32 as ScalarType>::ZERO,
    };
    plan.run(stream, Workspace::None, args)
}

/// Cold pool, other CUDA work first, then a GEMM inside a capture: a typed `Err`, not a crash. Then the two ways to warm the pool, and the
/// same GEMM captured and replayed with the right answer.
#[test]
fn a_gemm_inside_a_capture_with_a_cold_handle_pool_is_refused_then_works_once_warmed() {
    init().expect("driver init");
    let device = Device::get(0).expect("device 0");
    let ctx = Context::new(&device).expect("context");
    let stream = Stream::new(&ctx).expect("stream");

    // Other CUDA work before the capture (allocations, copies, a synchronize): the state Fuel's test was in.
    let a_host: Vec<f32> = (0..M * K).map(|i| (i % 7) as f32 + 1.0).collect();
    let b_host: Vec<f32> = (0..K * N).map(|i| (i % 5) as f32 - 1.0).collect();
    let a = DeviceBuffer::from_slice(&ctx, &a_host).expect("upload A");
    let b = DeviceBuffer::from_slice(&ctx, &b_host).expect("upload B");
    let mut d: DeviceBuffer<f32> = DeviceBuffer::zeros(&ctx, M * N).expect("alloc D");
    stream.synchronize().expect("sync");

    let desc = DenseGemmDescriptor {
        m: M as i32,
        n: N as i32,
        k: K as i32,
        batch: 1,
        layout: DenseGemmLayout::Rrr,
    };
    let plan = DenseGemmPlan::<f32>::select(&stream, &desc, PlanPreference::default())
        .expect("select dense plan");

    // 1. COLD pool (nothing has run a GEMM on this context): the captured GEMM is refused, typed, and the process lives.
    assert_eq!(
        baracuda_kernels::gemm::dense_gemm_pool_slots_claimed(),
        0,
        "control: the pool is cold"
    );
    let cold = std::cell::RefCell::new(None);
    let _ = stream.capture(CaptureMode::ThreadLocal, |s| {
        *cold.borrow_mut() = Some(run_gemm(&plan, s, &a, &b, &mut d));
        Ok(())
    });
    match cold.into_inner().expect("the capture closure ran") {
        Err(Error::Unsupported(why)) => assert!(
            why.contains("capturing") && why.contains("warm_dense_gemm_handle"),
            "the refusal must say what to do: {why}"
        ),
        other => panic!(
            "a cold-pool GEMM inside a capture must be refused with Error::Unsupported, got {other:?}"
        ),
    }
    assert_eq!(
        baracuda_kernels::gemm::dense_gemm_pool_slots_claimed(),
        0,
        "the refused call created and parked nothing"
    );

    // 2. Warm the pool BEFORE the capture: the handle is parked under this context's slot.
    baracuda_kernels::gemm::warm_dense_gemm_handle().expect("warm the handle");
    assert_eq!(baracuda_kernels::gemm::dense_gemm_pool_slots_claimed(), 1);

    // 3. The same GEMM, captured now, then replayed: correct result.
    let warm = std::cell::RefCell::new(None);
    let graph = stream
        .capture(CaptureMode::ThreadLocal, |s| {
            *warm.borrow_mut() = Some(run_gemm(&plan, s, &a, &b, &mut d));
            Ok(())
        })
        .expect("capture with a warm pool");
    warm.into_inner()
        .expect("the capture closure ran")
        .expect("a GEMM inside a capture with a warm pool runs");
    let exec = graph.instantiate().expect("instantiate");
    exec.launch(&stream).expect("launch");
    stream.synchronize().expect("sync after replay");
    let mut got = vec![0f32; M * N];
    d.copy_to_host(&mut got).expect("download D");
    for i in 0..M {
        for j in 0..N {
            let want: f32 = (0..K).map(|k| a_host[i * K + k] * b_host[k * N + j]).sum();
            assert!(
                (got[i * N + j] - want).abs() <= 1e-3,
                "D[{i}][{j}] = {} != {want}",
                got[i * N + j]
            );
        }
    }
}
