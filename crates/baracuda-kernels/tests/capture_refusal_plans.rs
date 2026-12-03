// SPDX-License-Identifier: MIT OR Apache-2.0
//! A plan that has no vendor handle yet must not create one while its stream is capturing: it returns `Error::Unsupported` and creates
//! nothing. A plan that already has its handle is not refused. Run each test by name in its own process under the gpu-run mutex.
#![cfg(feature = "device-tests")]

use baracuda_driver::{CaptureMode, Context, Device, DeviceBuffer, Stream, init};
use baracuda_kernels::{
    ElementKind, PlanPreference, RandomArgs, RandomDescriptor, RandomKind, RandomPlan, TensorMut,
    Workspace, contiguous_stride,
};

const N: usize = 16;

fn gpu() -> (Context, Stream) {
    init().expect("driver init");
    let device = Device::get(0).expect("device 0");
    let ctx = Context::new(&device).expect("context");
    let stream = Stream::new(&ctx).expect("stream");
    (ctx, stream)
}

fn plan(stream: &Stream) -> RandomPlan<f32, 1> {
    let desc = RandomDescriptor {
        kind: RandomKind::Uniform,
        shape: [N as i32],
        element: ElementKind::F32,
        param1: 0.0,
        param2: 1.0,
        seed: 7,
    };
    RandomPlan::<f32, 1>::select(stream, &desc, PlanPreference::default()).expect("select")
}

fn run(p: &RandomPlan<f32, 1>, s: &Stream, y: &mut DeviceBuffer<f32>) -> Result<(), String> {
    let shape = [N as i32];
    let args = RandomArgs::<f32, 1> {
        y: TensorMut::new(y.as_slice_mut(), shape, contiguous_stride(shape)).unwrap(),
    };
    p.run(s, Workspace::None, args).map_err(|e| e.to_string())
}

fn run_in_capture(
    p: &RandomPlan<f32, 1>,
    stream: &Stream,
    y: &mut DeviceBuffer<f32>,
) -> Result<(), String> {
    let mut out = Err("closure did not run".to_string());
    let _ = stream.capture(CaptureMode::ThreadLocal, |s| {
        out = run(p, s, y);
        Ok(())
    });
    println!("RESULT: {out:?}");
    out
}

#[test]
fn a_cold_plan_inside_a_capture_is_refused() {
    let (ctx, stream) = gpu();
    let mut y: DeviceBuffer<f32> = DeviceBuffer::zeros(&ctx, N).expect("alloc");
    let p = plan(&stream);
    let err = run_in_capture(&p, &stream, &mut y).expect_err("a cold plan must be refused");
    assert!(err.contains("has no vendor handle yet"), "{err}");
}

#[test]
fn control_a_warm_plan_is_not_refused() {
    let (ctx, stream) = gpu();
    let mut y: DeviceBuffer<f32> = DeviceBuffer::zeros(&ctx, N).expect("alloc");
    let p = plan(&stream);
    run(&p, &stream, &mut y).expect("eager run");
    stream.synchronize().expect("sync");
    if let Err(e) = run_in_capture(&p, &stream, &mut y) {
        assert!(!e.contains("has no vendor handle yet"), "{e}");
    }
}
