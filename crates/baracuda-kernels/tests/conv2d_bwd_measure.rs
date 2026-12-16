// SPDX-License-Identifier: MIT OR Apache-2.0
//! Measures every cuDNN backward-data and backward-filter algorithm against the pinned `ALGO_1`
//! on typical shapes (SA-49 item 2: backward stays pinned to `ALGO_1` with no picker; this is
//! the evidence for or against adding one).
//!
//! For each shape and dtype (f32, f16; NCHW) and each algorithm tag 0..=5 it asks cuDNN for the
//! workspace size (a non-zero status means the algorithm does not take this problem), runs it,
//! prints the mean wall time over `ITERS` stream-synchronised runs (min/median over `REPEATS`),
//! and asserts only that every algorithm that runs agrees with `ALGO_1` within a tolerance
//! relative to the output's scale. It asserts NO speed: timings are printed for a human to read
//! (`-- --nocapture`), one device.
//!
//! Run with `cargo gpu-test -p baracuda-kernels --features cudnn,device-tests --test conv2d_bwd_measure -- --nocapture`.
#![cfg(feature = "cudnn")]
#![cfg(feature = "device-tests")]

use core::ffi::c_void;
use std::time::Instant;

use baracuda_driver::{Context, Device, DeviceBuffer, Stream, init};
use baracuda_kernels_sys::{
    CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT, CUDNN_DATA_HALF, CUDNN_TENSOR_NCHW,
    cudnnConvolutionBackwardData, cudnnConvolutionBackwardFilter, cudnnCreate,
    cudnnCreateConvolutionDescriptor, cudnnCreateFilterDescriptor, cudnnCreateTensorDescriptor,
    cudnnDestroy, cudnnDestroyConvolutionDescriptor, cudnnDestroyFilterDescriptor,
    cudnnDestroyTensorDescriptor, cudnnGetConvolutionBackwardDataWorkspaceSize,
    cudnnGetConvolutionBackwardFilterWorkspaceSize, cudnnSetConvolution2dDescriptor,
    cudnnSetConvolutionGroupCount, cudnnSetFilter4dDescriptor, cudnnSetStream,
    cudnnSetTensor4dDescriptor,
};
use baracuda_types::DeviceRepr;
use half::f16;

const ITERS: u32 = 20;
const REPEATS: usize = 3;
const WARMUP: std::time::Duration = std::time::Duration::from_millis(500);
const PINNED: i32 = 1;
const ALGOS: std::ops::RangeInclusive<i32> = 0..=5;

/// `(label, n, c_in, h, w, c_out, kernel, pad, stride, dilation, groups)`.
type Shape = (
    &'static str,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
);

const SHAPES: [Shape; 10] = [
    ("3x3 s1 64ch 56x56", 8, 64, 56, 56, 64, 3, 1, 1, 1, 1),
    ("3x3 s1 128ch 28x28", 8, 128, 28, 28, 128, 3, 1, 1, 1, 1),
    ("3x3 s1 256ch 14x14", 8, 256, 14, 14, 256, 3, 1, 1, 1, 1),
    ("1x1 s1 256->64 56x56", 8, 256, 56, 56, 64, 1, 0, 1, 1, 1),
    ("7x7 s2 3->64 224x224", 8, 3, 224, 224, 64, 7, 3, 2, 1, 1),
    ("1x1 s1 64->256 56x56", 8, 64, 56, 56, 256, 1, 0, 1, 1, 1),
    ("1x1 s2 256->512 56x56", 8, 256, 56, 56, 512, 1, 0, 2, 1, 1),
    (
        "3x3 s1 g32 256ch 14x14",
        8,
        256,
        14,
        14,
        256,
        3,
        1,
        1,
        1,
        32,
    ),
    ("3x3 s1 d2 128ch 28x28", 8, 128, 28, 28, 128, 3, 2, 1, 2, 1),
    ("3x3 s2 64ch 56x56", 8, 64, 56, 56, 64, 3, 1, 2, 1, 1),
];

fn fill<T>(len: usize, mul: usize, from: fn(f32) -> T) -> Vec<T> {
    (0..len)
        .map(|i| from(((i * mul % 101) as f32 - 50.0) / 50.0))
        .collect()
}

struct Cfg<T> {
    dtype: i32,
    from: fn(f32) -> T,
    to: fn(T) -> f32,
    tol: f32,
}

/// Owns the cuDNN objects for one shape.
struct Problem {
    handle: *mut c_void,
    x: *mut c_void,
    y: *mut c_void,
    w: *mut c_void,
    conv: *mut c_void,
    dims: ([i32; 4], [i32; 4], [i32; 4]),
}

impl Problem {
    fn new<T: DeviceRepr + Copy + Default>(stream: &Stream, s: &Shape, cfg: &Cfg<T>) -> Self {
        let &(_, n, c_in, h, w, c_out, k, pad, stride, dil, groups) = s;
        let eff = dil * (k - 1) + 1;
        let (ho, wo) = (
            (h + 2 * pad - eff) / stride + 1,
            (w + 2 * pad - eff) / stride + 1,
        );
        let (mut handle, mut xd, mut yd, mut wd, mut cd) = (
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
        );
        // SAFETY: every out-pointer is a live local; each call's status is checked.
        unsafe {
            assert_eq!(cudnnCreate(&mut handle), 0);
            assert_eq!(cudnnSetStream(handle, stream.as_raw()), 0);
            assert_eq!(cudnnCreateTensorDescriptor(&mut xd), 0);
            assert_eq!(
                cudnnSetTensor4dDescriptor(xd, CUDNN_TENSOR_NCHW, cfg.dtype, n, c_in, h, w),
                0
            );
            assert_eq!(cudnnCreateTensorDescriptor(&mut yd), 0);
            assert_eq!(
                cudnnSetTensor4dDescriptor(yd, CUDNN_TENSOR_NCHW, cfg.dtype, n, c_out, ho, wo),
                0
            );
            assert_eq!(cudnnCreateFilterDescriptor(&mut wd), 0);
            assert_eq!(
                cudnnSetFilter4dDescriptor(
                    wd,
                    cfg.dtype,
                    CUDNN_TENSOR_NCHW,
                    c_out,
                    c_in / groups,
                    k,
                    k
                ),
                0
            );
            assert_eq!(cudnnCreateConvolutionDescriptor(&mut cd), 0);
            assert_eq!(
                cudnnSetConvolution2dDescriptor(
                    cd,
                    pad,
                    pad,
                    stride,
                    stride,
                    dil,
                    dil,
                    CUDNN_CROSS_CORRELATION,
                    CUDNN_DATA_FLOAT,
                ),
                0
            );
            assert_eq!(cudnnSetConvolutionGroupCount(cd, groups), 0);
        }
        Self {
            handle,
            x: xd,
            y: yd,
            w: wd,
            conv: cd,
            dims: (
                [n, c_in, h, w],
                [c_out, c_in / groups, k, k],
                [n, c_out, ho, wo],
            ),
        }
    }

    /// Workspace bytes for backward-data `algo`, or `None` if cuDNN refuses it for this problem.
    fn data_ws(&self, algo: i32) -> Option<usize> {
        let mut bytes = 0usize;
        // SAFETY: live descriptors and handle.
        let st = unsafe {
            cudnnGetConvolutionBackwardDataWorkspaceSize(
                self.handle,
                self.w,
                self.y,
                self.conv,
                self.x,
                algo,
                &mut bytes,
            )
        };
        (st == 0).then_some(bytes)
    }

    fn filter_ws(&self, algo: i32) -> Option<usize> {
        let mut bytes = 0usize;
        // SAFETY: live descriptors and handle.
        let st = unsafe {
            cudnnGetConvolutionBackwardFilterWorkspaceSize(
                self.handle,
                self.x,
                self.y,
                self.conv,
                self.w,
                algo,
                &mut bytes,
            )
        };
        (st == 0).then_some(bytes)
    }
}

impl Drop for Problem {
    fn drop(&mut self) {
        // SAFETY: each object was created in `new` and is destroyed once.
        unsafe {
            let _ = cudnnDestroyConvolutionDescriptor(self.conv);
            let _ = cudnnDestroyFilterDescriptor(self.w);
            let _ = cudnnDestroyTensorDescriptor(self.y);
            let _ = cudnnDestroyTensorDescriptor(self.x);
            let _ = cudnnDestroy(self.handle);
        }
    }
}

fn rel_diff(a: &[f32], b: &[f32]) -> f32 {
    let scale = a.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
    a.iter()
        .zip(b)
        .fold(0.0f32, |m, (x, y)| m.max((x - y).abs()))
        / scale
}

fn min_median(v: &mut [f64]) -> (f64, f64) {
    v.sort_by(f64::total_cmp);
    (v[0], v[v.len() / 2])
}

/// Times `once` after a busy warm-up; returns mean ms over `ITERS`.
fn time(stream: &Stream, mut once: impl FnMut() -> i32) -> Option<f64> {
    let warm = Instant::now();
    while warm.elapsed() < WARMUP {
        if once() != 0 {
            return None;
        }
        stream.synchronize().expect("warm-up sync");
    }
    let t = Instant::now();
    for _ in 0..ITERS {
        once();
    }
    stream.synchronize().expect("sync");
    Some(t.elapsed().as_secs_f64() * 1e3 / f64::from(ITERS))
}

fn measure<T: Copy + Default + DeviceRepr>(
    ctx: &Context,
    stream: &Stream,
    name: &str,
    cfg: &Cfg<T>,
) {
    eprintln!(
        "== {name} bwd-data / bwd-filter: shape | algo: ms min/med (x vs ALGO_1 med) | rel diff vs ALGO_1"
    );
    for s in &SHAPES {
        let p = Problem::new(stream, s, cfg);
        let (xs, ws, ys) = p.dims;
        let numel = |d: [i32; 4]| d.iter().product::<i32>() as usize;
        let dev_x = DeviceBuffer::from_slice(ctx, &fill(numel(xs), 37, cfg.from)).expect("up x");
        let dev_w = DeviceBuffer::from_slice(ctx, &fill(numel(ws), 53, cfg.from)).expect("up w");
        let dev_dy = DeviceBuffer::from_slice(ctx, &fill(numel(ys), 29, cfg.from)).expect("up dy");
        let dev_dx: DeviceBuffer<T> = DeviceBuffer::zeros(ctx, numel(xs)).expect("alloc dx");
        let dev_dw: DeviceBuffer<T> = DeviceBuffer::zeros(ctx, numel(ws)).expect("alloc dw");
        let (alpha, beta) = (1.0f32, 0.0f32);
        let pa = &alpha as *const f32 as *const c_void;
        let pb = &beta as *const f32 as *const c_void;

        for (pass, is_data) in [("bwd-data", true), ("bwd-filter", false)] {
            let mut pinned: Option<(f64, Vec<f32>)> = None;
            let mut rows = Vec::new();
            // The pinned algorithm first, so the others can be compared with it.
            let order: Vec<i32> = std::iter::once(PINNED)
                .chain(ALGOS.filter(|a| *a != PINNED))
                .collect();
            for algo in order {
                let ws_bytes = if is_data {
                    p.data_ws(algo)
                } else {
                    p.filter_ws(algo)
                };
                let Some(ws_bytes) = ws_bytes else {
                    rows.push(format!("{algo}: unsupported"));
                    continue;
                };
                let dev_ws: DeviceBuffer<u8> =
                    DeviceBuffer::zeros(ctx, ws_bytes.max(1)).expect("alloc ws");
                let ws_ptr = dev_ws.as_raw().0 as usize as *mut c_void;
                let mut once = || {
                    // SAFETY: live descriptors, buffers sized from the descriptors, workspace as asked.
                    unsafe {
                        if is_data {
                            cudnnConvolutionBackwardData(
                                p.handle,
                                pa,
                                p.w,
                                dev_w.as_raw().0 as *const c_void,
                                p.y,
                                dev_dy.as_raw().0 as *const c_void,
                                p.conv,
                                algo,
                                ws_ptr,
                                ws_bytes,
                                pb,
                                p.x,
                                dev_dx.as_raw().0 as *mut c_void,
                            )
                        } else {
                            cudnnConvolutionBackwardFilter(
                                p.handle,
                                pa,
                                p.x,
                                dev_x.as_raw().0 as *const c_void,
                                p.y,
                                dev_dy.as_raw().0 as *const c_void,
                                p.conv,
                                algo,
                                ws_ptr,
                                ws_bytes,
                                pb,
                                p.w,
                                dev_dw.as_raw().0 as *mut c_void,
                            )
                        }
                    }
                };
                if once() != 0 {
                    rows.push(format!("{algo}: refused at run"));
                    continue;
                }
                stream.synchronize().expect("sync");
                let mut times = Vec::new();
                for _ in 0..REPEATS {
                    match time(stream, &mut once) {
                        Some(ms) => times.push(ms),
                        None => break,
                    }
                }
                if times.is_empty() {
                    rows.push(format!("{algo}: refused at run"));
                    continue;
                }
                let (mn, md) = min_median(&mut times);
                let mut out =
                    vec![cfg.default_value(); if is_data { numel(xs) } else { numel(ws) }];
                if is_data {
                    dev_dx.copy_to_host(&mut out).expect("dl dx");
                } else {
                    dev_dw.copy_to_host(&mut out).expect("dl dw");
                }
                let out: Vec<f32> = out.into_iter().map(cfg.to).collect();
                let (speed, diff) = match &pinned {
                    None => (1.0, 0.0),
                    Some((pm, po)) => (pm / md, rel_diff(po, &out)),
                };
                rows.push(format!(
                    "{algo}: {mn:.3}/{md:.3} ({speed:.2}x) d={diff:.1e}"
                ));
                if pinned.is_none() {
                    pinned = Some((md, out));
                } else {
                    assert!(
                        diff < cfg.tol,
                        "{name} {pass} {} algo {algo}: differs by {diff}",
                        s.0
                    );
                }
            }
            eprintln!("{name} {pass} {} | {}", s.0, rows.join(" | "));
        }
    }
}

impl<T: Copy + Default + DeviceRepr> Cfg<T> {
    fn default_value(&self) -> T {
        T::default()
    }
}

#[test]
fn backward_algorithms_vs_pinned_on_typical_shapes() {
    init().expect("driver init");
    let device = Device::get(0).expect("device 0");
    let ctx = Context::new(&device).expect("context");
    let stream = Stream::new(&ctx).expect("stream");
    measure(
        &ctx,
        &stream,
        "f32",
        &Cfg::<f32> {
            dtype: CUDNN_DATA_FLOAT,
            from: |v| v,
            to: |v| v,
            tol: 1e-2,
        },
    );
    measure(
        &ctx,
        &stream,
        "f16",
        &Cfg::<f16> {
            dtype: CUDNN_DATA_HALF,
            from: f16::from_f32,
            to: f16::to_f32,
            tol: 5e-2,
        },
    );
}
