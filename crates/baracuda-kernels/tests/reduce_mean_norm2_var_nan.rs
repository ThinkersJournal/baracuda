// SPDX-License-Identifier: MIT OR Apache-2.0
//! Real-GPU test: `ReducePlan` Sum / Mean / Norm2 / Var / Std on rows with NaN and +-inf, and on rows where a half-precision accumulator
//! would overflow or stall (ROADMAP E0d).
//!
//! Both layouts run: reducing the contiguous axis (block kernel) and the strided axis (one thread folds the row serially).
//!
//! Reference: IEEE f64 over the row, rounded to the output dtype (torch accumulates f16 / bf16 reductions wider than the element).
#![cfg(feature = "device-tests")]

use baracuda_driver::{Context, Device, DeviceBuffer, Stream, init};
use baracuda_kernels::{
    ElementKind, PlanPreference, ReduceArgs, ReduceDescriptor, ReduceKind, ReducePlan, TensorMut,
    TensorRef, Workspace, contiguous_stride,
};
use half::{bf16, f16};

fn reference(row: &[f64], kind: ReduceKind) -> f64 {
    let n = row.len() as f64;
    let mean = row.iter().sum::<f64>() / n;
    let m2: f64 = row.iter().map(|x| (x - mean) * (x - mean)).sum();
    match kind {
        ReduceKind::Sum => row.iter().sum(),
        ReduceKind::Mean => mean,
        ReduceKind::Norm2 => row.iter().map(|x| x * x).sum::<f64>().sqrt(),
        ReduceKind::Var => m2 / (n - 1.0),
        ReduceKind::Std => (m2 / (n - 1.0)).sqrt(),
        _ => unreachable!(),
    }
}

/// Rows of equal length: special values, then magnitudes that are representable in f16 but whose sum or square is not.
fn rows(len: usize) -> Vec<(&'static str, Vec<f64>)> {
    let base = |i: usize| (i % 5) as f64 - 2.0;
    let with = |at: &[(usize, f64)]| {
        let mut v: Vec<f64> = (0..len).map(base).collect();
        for &(i, x) in at {
            v[i] = x;
        }
        v
    };
    vec![
        ("finite", with(&[])),
        ("nan first", with(&[(0, f64::NAN)])),
        ("nan last", with(&[(len - 1, f64::NAN)])),
        ("+inf", with(&[(3, f64::INFINITY)])),
        ("-inf", with(&[(3, f64::NEG_INFINITY)])),
        (
            "+inf and -inf",
            with(&[(1, f64::INFINITY), (4, f64::NEG_INFINITY)]),
        ),
        ("all 300", vec![300.0; len]),
        ("all 1", vec![1.0; len]),
    ]
}

macro_rules! test {
    ($name:ident, $T:ty, $elem:expr, $to:expr, $from:expr, $tol:expr) => {
        #[test]
        fn $name() {
            init().expect("driver init");
            let ctx = Context::new(&Device::get(0).expect("device 0")).expect("context");
            let stream = Stream::new(&ctx).expect("stream");
            let mut bad = Vec::new();
            // 23: small; 5000: past 2048 (f16 integer precision) and past 256 (bf16).
            for len in [23usize, 5000] {
                let data = rows(len);
                let n = data.len();
                for strided in [false, true] {
                let at = |i: usize| if strided { (i % n, i / n) } else { (i / len, i % len) };
                let flat: Vec<$T> = (0..n * len).map(|i| $to(data[at(i).0].1[at(i).1])).collect();
                let (shape, oshape, axis) = if strided {
                    ([len as i32, n as i32], [1, n as i32], 0)
                } else {
                    ([n as i32, len as i32], [n as i32, 1], 1)
                };
                let dx = DeviceBuffer::from_slice(&ctx, &flat).unwrap();
                for kind in [
                    ReduceKind::Sum,
                    ReduceKind::Mean,
                    ReduceKind::Norm2,
                    ReduceKind::Var,
                    ReduceKind::Std,
                ] {
                    let mut dy: DeviceBuffer<$T> = DeviceBuffer::zeros(&ctx, n).unwrap();
                    let desc = ReduceDescriptor::<2> {
                        kind,
                        input_shape: shape,
                        reduce_axis: axis,
                        element: $elem,
                        correction: 1,
                    };
                    let plan =
                        ReducePlan::<$T, 2>::select(&stream, &desc, PlanPreference::default())
                            .unwrap();
                    plan.run(
                        &stream,
                        Workspace::None,
                        ReduceArgs::<$T, 2> {
                            x: TensorRef::new(dx.as_slice(), shape, contiguous_stride(shape))
                                .unwrap(),
                            y: TensorMut::new(
                                dy.as_slice_mut(),
                                oshape,
                                contiguous_stride(oshape),
                            )
                            .unwrap(),
                        },
                    )
                    .unwrap();
                    stream.synchronize().unwrap();
                    let mut got = vec![$to(0.0); n];
                    dy.copy_to_host(&mut got).unwrap();
                    for (r, (label, row)) in data.iter().enumerate() {
                        let want = $from($to(reference(row, kind)));
                        let g = $from(got[r]);
                        let ok = if want.is_nan() {
                            g.is_nan()
                        } else if want.is_infinite() {
                            g == want
                        } else {
                            (g - want).abs() <= $tol * want.abs().max(1.0)
                        };
                        if !ok {
                            bad.push(format!("{kind:?} len {len} strided {strided} {label}: got {g}, want {want}"));
                        }
                    }
                }
            }
            }
            assert!(bad.is_empty(), "{} wrong:\n{}", bad.len(), bad.join("\n"));
        }
    };
}

test!(
    f32_,
    f32,
    ElementKind::F32,
    |v: f64| v as f32,
    |v: f32| v as f64,
    1e-3
);
test!(f64_, f64, ElementKind::F64, |v: f64| v, |v: f64| v, 1e-9);
test!(
    f16_,
    f16,
    ElementKind::F16,
    f16::from_f64,
    |v: f16| v.to_f64(),
    1e-2
);
test!(
    bf16_,
    bf16,
    ElementKind::Bf16,
    bf16::from_f64,
    |v: bf16| v.to_f64(),
    2e-2
);
