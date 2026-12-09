// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP E3: `f16` / `bf16` for grid sample, affine grid, RoI align / pool
//! (and their backwards) and NMS. Every input, intermediate sum and result is
//! exact in both half types, so each half run must equal the `f32` run.
#![cfg(feature = "device-tests")]

use baracuda_driver::{Context, Device, DeviceBuffer, Stream, init};
use baracuda_kernels::{
    AffineGridArgs, AffineGridDescriptor, AffineGridPlan, Element, GridSampleArgs,
    GridSampleBackwardArgs, GridSampleBackwardDescriptor, GridSampleBackwardPlan,
    GridSampleDescriptor, GridSamplePlan, NmsArgs, NmsDescriptor, NmsPlan, PlanPreference,
    RoiAlignArgs, RoiAlignBackwardArgs, RoiAlignBackwardDescriptor, RoiAlignBackwardPlan,
    RoiAlignDescriptor, RoiAlignPlan, RoiPoolArgs, RoiPoolBackwardArgs, RoiPoolBackwardDescriptor,
    RoiPoolBackwardPlan, RoiPoolDescriptor, RoiPoolPlan, TensorMut, TensorRef, Workspace,
    contiguous_stride,
};
use baracuda_types::DeviceRepr;
use half::{bf16, f16};

fn setup() -> (Context, Stream) {
    init().expect("driver init");
    let device = Device::get(0).expect("device 0");
    let ctx = Context::new(&device).expect("context");
    let stream = Stream::new(&ctx).expect("stream");
    (ctx, stream)
}

trait Value: Element + DeviceRepr + Copy {
    fn of(v: f32) -> Self;
    fn get(self) -> f32;
}
impl Value for f32 {
    fn of(v: f32) -> Self {
        v
    }
    fn get(self) -> f32 {
        self
    }
}
impl Value for f16 {
    fn of(v: f32) -> Self {
        f16::from_f32(v)
    }
    fn get(self) -> f32 {
        self.to_f32()
    }
}
impl Value for bf16 {
    fn of(v: f32) -> Self {
        bf16::from_f32(v)
    }
    fn get(self) -> f32 {
        self.to_f32()
    }
}

fn up<T: Value>(ctx: &Context, v: &[f32]) -> DeviceBuffer<T> {
    let host: Vec<T> = v.iter().map(|&x| T::of(x)).collect();
    DeviceBuffer::from_slice(ctx, &host).unwrap()
}

fn down<T: Value>(buf: &DeviceBuffer<T>, len: usize) -> Vec<f32> {
    let mut host = vec![T::of(0.0); len];
    buf.copy_to_host(&mut host).unwrap();
    host.into_iter().map(Value::get).collect()
}

macro_rules! view {
    ($buf:expr, $shape:expr) => {
        TensorRef::new($buf.as_slice(), $shape, contiguous_stride($shape)).unwrap()
    };
}
macro_rules! view_mut {
    ($buf:expr, $shape:expr) => {
        TensorMut::new($buf.as_slice_mut(), $shape, contiguous_stride($shape)).unwrap()
    };
}

/// `(output, dinput, dgrid)` of a 2-channel 4x4 sample on a grid shifted half
/// a pixel from the pixel centres, so every bilinear weight is 1/4.
fn grid_sample<T: Value>() -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (ctx, stream) = setup();
    let (n, c, s) = (1, 2, 4);
    let input: Vec<f32> = (0..32).map(|i| (i % 7) as f32).collect();
    let mut grid = Vec::new();
    for y in 0..s {
        for x in 0..s {
            grid.push((2 * x + 1) as f32 / s as f32 - 1.0 + 0.25);
            grid.push((2 * y + 1) as f32 / s as f32 - 1.0 + 0.25);
        }
    }
    let (si, sg) = ([n, c, s, s], [n, s, s, 2]);
    let dev_in = up::<T>(&ctx, &input);
    let dev_grid = up::<T>(&ctx, &grid);
    let dev_dout = up::<T>(&ctx, &[4.0; 32]);
    let mut dev_out = up::<T>(&ctx, &[0.0; 32]);
    let mut dev_din = up::<T>(&ctx, &[0.0; 32]);
    let mut dev_dgrid = up::<T>(&ctx, &[0.0; 32]);
    let desc = GridSampleDescriptor {
        n,
        c,
        ih: s,
        iw: s,
        oh: s,
        ow: s,
        element: T::KIND,
    };
    GridSamplePlan::<T>::select(&stream, &desc, PlanPreference::default())
        .unwrap()
        .run(
            &stream,
            Workspace::None,
            GridSampleArgs {
                input: view!(dev_in, si),
                grid: view!(dev_grid, sg),
                output: view_mut!(dev_out, si),
            },
        )
        .unwrap();
    let desc = GridSampleBackwardDescriptor {
        n,
        c,
        ih: s,
        iw: s,
        oh: s,
        ow: s,
        element: T::KIND,
    };
    GridSampleBackwardPlan::<T>::select(&stream, &desc, PlanPreference::default())
        .unwrap()
        .run(
            &stream,
            Workspace::None,
            GridSampleBackwardArgs {
                dout: view!(dev_dout, si),
                input: view!(dev_in, si),
                grid: view!(dev_grid, sg),
                dinput: view_mut!(dev_din, si),
                dgrid: view_mut!(dev_dgrid, sg),
            },
        )
        .unwrap();
    stream.synchronize().unwrap();
    (down(&dev_out, 32), down(&dev_din, 32), down(&dev_dgrid, 32))
}

fn affine_grid<T: Value>() -> Vec<f32> {
    let (ctx, stream) = setup();
    let (n, s) = (2, 4);
    let theta = [
        1.0, 0.0, 0.0, 0.0, 1.0, 0.0, // identity
        0.0, 0.5, 0.25, -1.0, 0.0, 0.5,
    ];
    let dev_theta = up::<T>(&ctx, &theta);
    let mut dev_grid = up::<T>(&ctx, &[0.0; 64]);
    let desc = AffineGridDescriptor {
        n,
        oh: s,
        ow: s,
        element: T::KIND,
    };
    AffineGridPlan::<T>::select(&stream, &desc, PlanPreference::default())
        .unwrap()
        .run(
            &stream,
            Workspace::None,
            AffineGridArgs {
                theta: view!(dev_theta, [n, 2, 3]),
                grid: view_mut!(dev_grid, [n, s, s, 2]),
            },
        )
        .unwrap();
    stream.synchronize().unwrap();
    down(&dev_grid, 64)
}

/// Two images, two RoIs (one in each), pooled to 2x2.
const ROIS: [f32; 10] = [0.0, 0.0, 0.0, 4.0, 4.0, 1.0, 0.0, 0.0, 4.0, 4.0];

fn roi_input() -> Vec<f32> {
    (0..32).map(|i| ((i * 3) % 8) as f32 * 16.0).collect()
}

fn roi_dout() -> Vec<f32> {
    (0..8).map(|i| (i + 1) as f32 * 16.0).collect()
}

fn roi_align<T: Value>() -> (Vec<f32>, Vec<f32>) {
    let (ctx, stream) = setup();
    let (si, sr, so) = ([2, 1, 4, 4], [2, 5], [2, 1, 2, 2]);
    let dev_in = up::<T>(&ctx, &roi_input());
    let dev_rois = up::<T>(&ctx, &ROIS);
    let dev_dout = up::<T>(&ctx, &roi_dout());
    let mut dev_out = up::<T>(&ctx, &[0.0; 8]);
    let mut dev_din = up::<T>(&ctx, &[0.0; 32]);
    let desc = RoiAlignDescriptor {
        n: 2,
        c: 1,
        h: 4,
        w: 4,
        num_rois: 2,
        pooled_h: 2,
        pooled_w: 2,
        spatial_scale: 1.0,
        sampling_ratio: 2,
        aligned: false,
        element: T::KIND,
    };
    RoiAlignPlan::<T>::select(&stream, &desc, PlanPreference::default())
        .unwrap()
        .run(
            &stream,
            Workspace::None,
            RoiAlignArgs {
                input: view!(dev_in, si),
                rois: view!(dev_rois, sr),
                output: view_mut!(dev_out, so),
            },
        )
        .unwrap();
    let desc = RoiAlignBackwardDescriptor {
        n: 2,
        c: 1,
        h: 4,
        w: 4,
        num_rois: 2,
        pooled_h: 2,
        pooled_w: 2,
        spatial_scale: 1.0,
        sampling_ratio: 2,
        aligned: false,
        element: T::KIND,
    };
    RoiAlignBackwardPlan::<T>::select(&stream, &desc, PlanPreference::default())
        .unwrap()
        .run(
            &stream,
            Workspace::None,
            RoiAlignBackwardArgs {
                dout: view!(dev_dout, so),
                rois: view!(dev_rois, sr),
                dinput: view_mut!(dev_din, si),
            },
        )
        .unwrap();
    stream.synchronize().unwrap();
    (down(&dev_out, 8), down(&dev_din, 32))
}

fn roi_pool<T: Value>() -> (Vec<f32>, Vec<i32>, Vec<f32>) {
    let (ctx, stream) = setup();
    let (si, sr, so) = ([2, 1, 4, 4], [2, 5], [2, 1, 2, 2]);
    let dev_in = up::<T>(&ctx, &roi_input());
    let dev_rois = up::<T>(&ctx, &ROIS);
    let dev_dout = up::<T>(&ctx, &roi_dout());
    let mut dev_out = up::<T>(&ctx, &[0.0; 8]);
    let mut dev_arg = DeviceBuffer::from_slice(&ctx, &[0i32; 8]).unwrap();
    let mut dev_din = up::<T>(&ctx, &[0.0; 32]);
    let desc = RoiPoolDescriptor {
        n: 2,
        c: 1,
        h: 4,
        w: 4,
        num_rois: 2,
        pooled_h: 2,
        pooled_w: 2,
        spatial_scale: 1.0,
        element: T::KIND,
    };
    RoiPoolPlan::<T>::select(&stream, &desc, PlanPreference::default())
        .unwrap()
        .run(
            &stream,
            Workspace::None,
            RoiPoolArgs {
                input: view!(dev_in, si),
                rois: view!(dev_rois, sr),
                output: view_mut!(dev_out, so),
                argmax: view_mut!(dev_arg, so),
            },
        )
        .unwrap();
    let desc = RoiPoolBackwardDescriptor {
        n: 2,
        c: 1,
        h: 4,
        w: 4,
        num_rois: 2,
        pooled_h: 2,
        pooled_w: 2,
        element: T::KIND,
    };
    RoiPoolBackwardPlan::<T>::select(&stream, &desc, PlanPreference::default())
        .unwrap()
        .run(
            &stream,
            Workspace::None,
            RoiPoolBackwardArgs {
                dout: view!(dev_dout, so),
                rois: view!(dev_rois, sr),
                argmax: view!(dev_arg, so),
                dinput: view_mut!(dev_din, si),
            },
        )
        .unwrap();
    stream.synchronize().unwrap();
    let mut argmax = vec![0i32; 8];
    dev_arg.copy_to_host(&mut argmax).unwrap();
    (down(&dev_out, 8), argmax, down(&dev_din, 32))
}

fn nms<T: Value>() -> (Vec<u8>, i32) {
    let (ctx, stream) = setup();
    // Box 1 overlaps box 0 (IoU 81/119); box 2 is disjoint.
    let boxes = [
        0.0, 0.0, 10.0, 10.0, 1.0, 1.0, 11.0, 11.0, 20.0, 20.0, 30.0, 30.0,
    ];
    let dev_boxes = up::<T>(&ctx, &boxes);
    let mut dev_mask = DeviceBuffer::from_slice(&ctx, &[9u8; 3]).unwrap();
    let mut dev_count = DeviceBuffer::from_slice(&ctx, &[-1i32]).unwrap();
    let desc = NmsDescriptor {
        num_boxes: 3,
        iou_threshold: 0.5,
        element: T::KIND,
    };
    NmsPlan::<T>::select(&stream, &desc, PlanPreference::default())
        .unwrap()
        .run(
            &stream,
            Workspace::None,
            NmsArgs {
                boxes: view!(dev_boxes, [3, 4]),
                keep_mask: view_mut!(dev_mask, [3]),
                count: view_mut!(dev_count, [1]),
            },
        )
        .unwrap();
    stream.synchronize().unwrap();
    let mut mask = [0u8; 3];
    let mut count = [0i32];
    dev_mask.copy_to_host(&mut mask).unwrap();
    dev_count.copy_to_host(&mut count).unwrap();
    (mask.to_vec(), count[0])
}

#[test]
fn grid_sample_half_matches_f32() {
    let want = grid_sample::<f32>();
    assert!(want.0.iter().any(|&v| v != 0.0));
    assert!(want.1.iter().any(|&v| v != 0.0));
    assert!(want.2.iter().any(|&v| v != 0.0));
    assert_eq!(grid_sample::<f16>(), want);
    assert_eq!(grid_sample::<bf16>(), want);
}

#[test]
fn affine_grid_half_matches_f32() {
    let want = affine_grid::<f32>();
    assert!(want.iter().any(|&v| v != 0.0));
    assert_eq!(affine_grid::<f16>(), want);
    assert_eq!(affine_grid::<bf16>(), want);
}

#[test]
fn roi_align_half_matches_f32() {
    let want = roi_align::<f32>();
    assert!(want.0.iter().any(|&v| v != 0.0));
    assert!(want.1.iter().any(|&v| v != 0.0));
    assert_eq!(roi_align::<f16>(), want);
    assert_eq!(roi_align::<bf16>(), want);
}

#[test]
fn roi_pool_half_matches_f32() {
    let want = roi_pool::<f32>();
    assert!(want.0.iter().any(|&v| v != 0.0));
    assert!(want.2.iter().any(|&v| v != 0.0));
    assert_eq!(roi_pool::<f16>(), want);
    assert_eq!(roi_pool::<bf16>(), want);
}

#[test]
fn nms_half() {
    let want = (vec![1u8, 0, 1], 2);
    assert_eq!(nms::<f16>(), want);
    assert_eq!(nms::<bf16>(), want);
}

#[test]
fn roi_plans_refuse_a_batch_the_dtype_cannot_index() {
    let (_ctx, stream) = setup();
    fn ok<T: Value>(stream: &Stream, n: i32) -> bool {
        let desc = RoiPoolDescriptor {
            n,
            c: 1,
            h: 4,
            w: 4,
            num_rois: 1,
            pooled_h: 2,
            pooled_w: 2,
            spatial_scale: 1.0,
            element: T::KIND,
        };
        RoiPoolPlan::<T>::select(stream, &desc, PlanPreference::default()).is_ok()
    }
    assert!(ok::<bf16>(&stream, 256));
    assert!(!ok::<bf16>(&stream, 257));
    assert!(ok::<f16>(&stream, 2048));
    assert!(!ok::<f16>(&stream, 2049));
    assert!(ok::<f32>(&stream, 2049));
}
