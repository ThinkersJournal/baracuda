// SPDX-License-Identifier: MIT OR Apache-2.0
//! The facades that create a vendor handle or plan PER CALL (cuDNN conv and pool, cuRAND, cuFFT, cuSOLVER) must not create it while the
//! stream is capturing: creation allocates device memory, which a capture does not allow (see `gemm_dense_cold_capture.rs` for the dense
//! GEMM facade). Each test calls ONE facade function inside `Stream::capture` and expects status `3` (not supported) with nothing created.
//!
//! Each test prints `RESULT: status=<n>`; run each test by name in its own process. The cuDNN tests need the `cudnn` feature
//! (`--features device-tests,cudnn`). Run by hand: `<test exe> --exact <name> --nocapture` under the gpu-run mutex.
#![cfg(feature = "device-tests")]

use core::ffi::c_void;

use baracuda_driver::{CaptureMode, Context, Device, DeviceBuffer, Stream, init};

const NOT_SUPPORTED: i32 = 3;

fn gpu() -> (Context, Stream) {
    init().expect("driver init");
    let device = Device::get(0).expect("device 0");
    let ctx = Context::new(&device).expect("context");
    let stream = Stream::new(&ctx).expect("stream");
    (ctx, stream)
}

fn zeros(ctx: &Context, bytes: usize) -> DeviceBuffer<u8> {
    DeviceBuffer::zeros(ctx, bytes).expect("alloc")
}

fn ptr(b: &DeviceBuffer<u8>) -> *mut c_void {
    b.as_raw().0 as *mut c_void
}

/// The workspace cuSOLVER's Cholesky needs for a 2x2 matrix (queried OUTSIDE any capture: the query itself creates a handle).
fn cholesky_workspace(ctx: &Context) -> (DeviceBuffer<u8>, usize) {
    let mut bytes: usize = 0;
    let st = unsafe {
        baracuda_kernels_sys::baracuda_kernels_cholesky_f32_workspace_size(2, 2, &mut bytes)
    };
    assert_eq!(st, 0, "workspace size query");
    (zeros(ctx, bytes.max(4)), bytes)
}

/// Run `call` (one facade FFI call on the capturing stream's raw handle) inside a capture; return its status.
fn in_capture(stream: &Stream, name: &str, call: impl FnOnce(*mut c_void) -> i32) -> i32 {
    println!("STEP: {name} inside Stream::capture");
    let status = std::cell::Cell::new(-1);
    let _ = stream.capture(CaptureMode::ThreadLocal, |s| {
        status.set(call(s.as_raw()));
        Ok(())
    });
    println!("RESULT: status={}", status.get());
    status.get()
}

#[cfg(feature = "cudnn")]
#[test]
fn conv2d_cudnn_inside_a_capture_is_refused() {
    let (ctx, stream) = gpu();
    let (x, w, y) = (zeros(&ctx, 25 * 4), zeros(&ctx, 9 * 4), zeros(&ctx, 9 * 4));
    let st = in_capture(&stream, "conv_2d_fw_f32", |s| unsafe {
        baracuda_kernels_sys::baracuda_kernels_conv_2d_fw_f32_run(
            1,
            1,
            1,
            5,
            5,
            3,
            3,
            3,
            3,
            1,
            1,
            0,
            0,
            1,
            1,
            1,
            ptr(&x) as *const c_void,
            ptr(&w) as *const c_void,
            ptr(&y),
            core::ptr::null_mut(),
            0,
            s,
        )
    });
    assert_eq!(
        st, NOT_SUPPORTED,
        "a cuDNN conv inside a capture must be refused"
    );
}

#[cfg(feature = "cudnn")]
#[test]
fn pool1d_cudnn_inside_a_capture_is_refused() {
    let (ctx, stream) = gpu();
    let (x, y) = (zeros(&ctx, 8 * 4), zeros(&ctx, 4 * 4));
    let st = in_capture(&stream, "max_pool_1d_fw_f32", |s| unsafe {
        baracuda_kernels_sys::baracuda_kernels_max_pool_1d_fw_f32_run(
            1,
            1,
            8,
            4,
            2,
            2,
            0,
            ptr(&x) as *const c_void,
            ptr(&y),
            s,
        )
    });
    assert_eq!(
        st, NOT_SUPPORTED,
        "a cuDNN pool inside a capture must be refused"
    );
}

#[test]
fn curand_uniform_inside_a_capture_is_refused() {
    let (ctx, stream) = gpu();
    let y = zeros(&ctx, 16 * 4);
    let st = in_capture(&stream, "curand_uniform_f32", |s| unsafe {
        baracuda_kernels_sys::baracuda_kernels_curand_uniform_f32_run(
            16,
            0.0,
            1.0,
            1,
            ptr(&y),
            core::ptr::null_mut(),
            0,
            s,
        )
    });
    assert_eq!(
        st, NOT_SUPPORTED,
        "a cuRAND generator inside a capture must be refused"
    );
}

#[test]
fn cufft_1d_inside_a_capture_is_refused() {
    let (ctx, stream) = gpu();
    let (x, y) = (zeros(&ctx, 8 * 8), zeros(&ctx, 8 * 8));
    let st = in_capture(&stream, "fft_1d_c32", |s| unsafe {
        baracuda_kernels_sys::baracuda_kernels_fft_1d_c32_run(
            8,
            1,
            0,
            ptr(&x),
            ptr(&y),
            core::ptr::null_mut(),
            0,
            s,
        )
    });
    assert_eq!(
        st, NOT_SUPPORTED,
        "a cuFFT plan inside a capture must be refused"
    );
}

#[test]
fn cusolver_cholesky_inside_a_capture_is_refused() {
    let (ctx, stream) = gpu();
    let (a, info) = (zeros(&ctx, 4 * 4), zeros(&ctx, 4));
    let ws = cholesky_workspace(&ctx);
    let st = in_capture(&stream, "cholesky_f32", |s| unsafe {
        baracuda_kernels_sys::baracuda_kernels_cholesky_f32_run(
            0,
            2,
            2,
            ptr(&a),
            ptr(&info) as *mut i32,
            ptr(&ws.0),
            ws.1,
            s,
        )
    });
    assert_eq!(
        st, NOT_SUPPORTED,
        "a cuSOLVER handle inside a capture must be refused"
    );
}

// ---------------------------------------------------------------------------------------------------------------------------------
// CONTROLS: the SAME call outside any capture. Each must run to a status (0 success, or 4 workspace-too-small for the cuDNN calls that were
// given no workspace), never 3. They prove the refused call's arguments are valid, so the refusal above is the capture's doing.
// ---------------------------------------------------------------------------------------------------------------------------------

fn eager(stream: &Stream, name: &str, call: impl FnOnce(*mut c_void) -> i32) -> i32 {
    let st = call(stream.as_raw());
    stream.synchronize().expect("sync");
    println!("CONTROL-RESULT: eager {name} status={st}");
    st
}

#[cfg(feature = "cudnn")]
#[test]
fn control_conv2d_cudnn_outside_a_capture_runs() {
    let (ctx, stream) = gpu();
    let (x, w, y) = (zeros(&ctx, 25 * 4), zeros(&ctx, 9 * 4), zeros(&ctx, 9 * 4));
    let st = eager(&stream, "conv_2d_fw_f32", |s| unsafe {
        baracuda_kernels_sys::baracuda_kernels_conv_2d_fw_f32_run(
            1,
            1,
            1,
            5,
            5,
            3,
            3,
            3,
            3,
            1,
            1,
            0,
            0,
            1,
            1,
            1,
            ptr(&x) as *const c_void,
            ptr(&w) as *const c_void,
            ptr(&y),
            core::ptr::null_mut(),
            0,
            s,
        )
    });
    assert!(
        st == 0 || st == 4,
        "an eager conv must run (0) or ask for a workspace (4), got {st}"
    );
}

#[cfg(feature = "cudnn")]
#[test]
fn control_pool1d_cudnn_outside_a_capture_runs() {
    let (ctx, stream) = gpu();
    let (x, y) = (zeros(&ctx, 8 * 4), zeros(&ctx, 4 * 4));
    let st = eager(&stream, "max_pool_1d_fw_f32", |s| unsafe {
        baracuda_kernels_sys::baracuda_kernels_max_pool_1d_fw_f32_run(
            1,
            1,
            8,
            4,
            2,
            2,
            0,
            ptr(&x) as *const c_void,
            ptr(&y),
            s,
        )
    });
    assert_eq!(st, 0, "an eager pool must run");
}

#[test]
fn control_curand_uniform_outside_a_capture_runs() {
    let (ctx, stream) = gpu();
    let y = zeros(&ctx, 16 * 4);
    let st = eager(&stream, "curand_uniform_f32", |s| unsafe {
        baracuda_kernels_sys::baracuda_kernels_curand_uniform_f32_run(
            16,
            0.0,
            1.0,
            1,
            ptr(&y),
            core::ptr::null_mut(),
            0,
            s,
        )
    });
    assert_eq!(st, 0, "an eager cuRAND call must run");
}

#[test]
fn control_cufft_1d_outside_a_capture_runs() {
    let (ctx, stream) = gpu();
    let (x, y) = (zeros(&ctx, 8 * 8), zeros(&ctx, 8 * 8));
    let st = eager(&stream, "fft_1d_c32", |s| unsafe {
        baracuda_kernels_sys::baracuda_kernels_fft_1d_c32_run(
            8,
            1,
            0,
            ptr(&x),
            ptr(&y),
            core::ptr::null_mut(),
            0,
            s,
        )
    });
    assert_eq!(st, 0, "an eager cuFFT call must run");
}

#[test]
fn control_cusolver_cholesky_outside_a_capture_runs() {
    let (ctx, stream) = gpu();
    let (a, info) = (zeros(&ctx, 4 * 4), zeros(&ctx, 4));
    let ws = cholesky_workspace(&ctx);
    let st = eager(&stream, "cholesky_f32", |s| unsafe {
        baracuda_kernels_sys::baracuda_kernels_cholesky_f32_run(
            0,
            2,
            2,
            ptr(&a),
            ptr(&info) as *mut i32,
            ptr(&ws.0),
            ws.1,
            s,
        )
    });
    assert_eq!(st, 0, "an eager cholesky must run");
}
