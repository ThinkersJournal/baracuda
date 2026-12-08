// SPDX-License-Identifier: MIT OR Apache-2.0
//! Real-GPU test (ROADMAP E0d): `ReduceBackwardPlan` LogSumExp and Max / Min on rows holding infinities and NaN.
//!
//! LogSumExp backward is `dy * exp(x - y)` in IEEE arithmetic: where `x` and `y` are the same infinity, or either is NaN, the cell is NaN.
//! Max / Min backward routes by `x == y`, so an infinite extremum receives the gradient like any other value.
#![cfg(feature = "device-tests")]

use baracuda_driver::{Context, Device, DeviceBuffer, Stream, init};
use baracuda_kernels::{
    ElementKind, PlanPreference, ReduceBackwardArgs, ReduceBackwardDescriptor, ReduceBackwardPlan,
    ReduceKind, TensorMut, TensorRef, Workspace, contiguous_stride,
};
use half::{bf16, f16};

const INF: f64 = f64::INFINITY;
const NAN: f64 = f64::NAN;

/// (kind, x, forward y, expected dx for dy = 4).
const CASES: [(ReduceKind, [f64; 3], f64, [f64; 3]); 6] = [
    (ReduceKind::LogSumExp, [1.0, INF, 2.0], INF, [0.0, NAN, 0.0]),
    (
        ReduceKind::LogSumExp,
        [-INF, -INF, -INF],
        -INF,
        [NAN, NAN, NAN],
    ),
    (
        ReduceKind::LogSumExp,
        [-INF, 0.0, -INF],
        0.0,
        [0.0, 4.0, 0.0],
    ),
    (ReduceKind::LogSumExp, [1.0, NAN, 2.0], NAN, [NAN, NAN, NAN]),
    (ReduceKind::Max, [1.0, INF, INF], INF, [0.0, 2.0, 2.0]),
    (ReduceKind::Min, [-INF, 1.0, -INF], -INF, [2.0, 0.0, 2.0]),
];

macro_rules! test {
    ($name:ident, $T:ty, $elem:expr, $to:expr, $from:expr) => {
        #[test]
        fn $name() {
            init().expect("driver init");
            let ctx = Context::new(&Device::get(0).expect("device 0")).expect("context");
            let stream = Stream::new(&ctx).expect("stream");
            let shape = [1i32, 3];
            let dshape = [1i32, 1];
            let mut bad = Vec::new();
            for (kind, x, y, want) in CASES {
                let x: Vec<$T> = x.iter().map(|v| $to(*v)).collect();
                let dev_x = DeviceBuffer::from_slice(&ctx, &x).unwrap();
                let dev_y = DeviceBuffer::from_slice(&ctx, &[$to(y)]).unwrap();
                let dev_dy = DeviceBuffer::from_slice(&ctx, &[$to(4.0)]).unwrap();
                // Pre-filled with 7 so a cell the kernel never writes cannot pass as 0.
                let mut dev_dx = DeviceBuffer::from_slice(&ctx, &[$to(7.0); 3]).unwrap();
                let desc = ReduceBackwardDescriptor::<2> {
                    kind,
                    input_shape: shape,
                    reduce_axis: 1,
                    element: $elem,
                    correction: 1,
                };
                let plan =
                    ReduceBackwardPlan::<$T, 2>::select(&stream, &desc, PlanPreference::default())
                        .unwrap();
                plan.run(
                    &stream,
                    Workspace::None,
                    ReduceBackwardArgs::<$T, 2> {
                        dy: TensorRef::new(dev_dy.as_slice(), dshape, contiguous_stride(dshape))
                            .unwrap(),
                        x: Some(
                            TensorRef::new(dev_x.as_slice(), shape, contiguous_stride(shape))
                                .unwrap(),
                        ),
                        y: Some(
                            TensorRef::new(dev_y.as_slice(), dshape, contiguous_stride(dshape))
                                .unwrap(),
                        ),
                        dx: TensorMut::new(dev_dx.as_slice_mut(), shape, contiguous_stride(shape))
                            .unwrap(),
                    },
                )
                .unwrap();
                stream.synchronize().unwrap();
                let mut got = [$to(0.0); 3];
                dev_dx.copy_to_host(&mut got).unwrap();
                let got: Vec<f64> = got.iter().map(|v| $from(*v)).collect();
                let ok = got.iter().zip(want).all(|(g, w)| {
                    if w.is_nan() {
                        g.is_nan()
                    } else {
                        (g - w).abs() < 0.05
                    }
                });
                if !ok {
                    bad.push(format!("{kind:?} x={x:?}: got {got:?}, want {want:?}"));
                }
            }
            assert!(bad.is_empty(), "{}", bad.join("\n"));
        }
    };
}

test!(
    nonfinite_f32,
    f32,
    ElementKind::F32,
    |v: f64| v as f32,
    |v: f32| v as f64
);
test!(nonfinite_f64, f64, ElementKind::F64, |v: f64| v, |v: f64| v);
test!(
    nonfinite_f16,
    f16,
    ElementKind::F16,
    f16::from_f64,
    |v: f16| v.to_f64()
);
test!(
    nonfinite_bf16,
    bf16,
    ElementKind::Bf16,
    bf16::from_f64,
    |v: bf16| v.to_f64()
);
