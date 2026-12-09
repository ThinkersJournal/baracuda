// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP E3: `f16` / `bf16` for the ten segment backward plans. The mean case
//! has a segment of 70000 rows, a count `f16` cannot hold, and the prod case
//! has a `prod / x` of 65536, past the `f16` range, with a gradient inside it.
#![cfg(feature = "device-tests")]

use baracuda_driver::{Context, Device, DeviceBuffer, Stream, init};
use baracuda_kernels::*;
use baracuda_types::DeviceRepr;
use half::{bf16, f16};

trait Half: Element + DeviceRepr + Copy + PartialEq + std::fmt::Debug {
    fn of(v: f32) -> Self;
}
impl Half for f16 {
    fn of(v: f32) -> Self {
        f16::from_f32(v)
    }
}
impl Half for bf16 {
    fn of(v: f32) -> Self {
        bf16::from_f32(v)
    }
}

/// One backward launch over `[N, 1]` rows and 3 segments. `$extra` are the
/// forward tensors the op needs, each `(field, host values, length)`.
macro_rules! check {
    ($ctx:ident, $stream:ident, $t:ty, $plan:ident, $desc:ident, $args:ident, $seg:expr, $d_out:expr, [$(($field:ident, $vals:expr)),*], $want:expr) => {{
        let seg: Vec<i32> = $seg;
        let want: Vec<f32> = $want;
        let n = seg.len() as i32;
        let d_out: Vec<$t> = $d_out.iter().map(|&v| <$t>::of(v)).collect();
        let dev_dout = DeviceBuffer::from_slice(&$ctx, &d_out).unwrap();
        let dev_seg = DeviceBuffer::from_slice(&$ctx, &seg).unwrap();
        $(
            let host: Vec<$t> = $vals.iter().map(|&v| <$t>::of(v)).collect();
            let $field = (DeviceBuffer::from_slice(&$ctx, &host).unwrap(), host.len() as i32);
        )*
        // 99 is not a gradient of any case here, so an unwritten cell fails.
        let mut dev_din =
            DeviceBuffer::from_slice(&$ctx, &vec![<$t>::of(99.0); seg.len()]).unwrap();
        let desc = $desc {
            num_inputs: n,
            embedding_dim: 1,
            num_segments: 3,
            element: <$t as KernelDtype>::KIND,
        };
        let plan = $plan::<$t>::select(&$stream, &desc, PlanPreference::default()).unwrap();
        let mut ws =
            DeviceBuffer::from_slice(&$ctx, &vec![0x5au8; plan.workspace_size().max(4)]).unwrap();
        plan.run(
            &$stream,
            Workspace::Borrowed(ws.as_slice_mut()),
            $args::<$t> {
                d_output: TensorRef::new(dev_dout.as_slice(), [3, 1], contiguous_stride([3, 1]))
                    .unwrap(),
                segment_ids: TensorRef::new(dev_seg.as_slice(), [n], contiguous_stride([n]))
                    .unwrap(),
                $(
                    $field: TensorRef::new(
                        $field.0.as_slice(),
                        [$field.1, 1],
                        contiguous_stride([$field.1, 1]),
                    )
                    .unwrap(),
                )*
                d_input: TensorMut::new(dev_din.as_slice_mut(), [n, 1], contiguous_stride([n, 1]))
                    .unwrap(),
            },
        )
        .unwrap();
        $stream.synchronize().unwrap();
        let mut got = vec![<$t>::of(0.0); seg.len()];
        dev_din.copy_to_host(&mut got).unwrap();
        let want: Vec<$t> = want.into_iter().map(<$t>::of).collect();
        let bad = got.iter().zip(&want).position(|(g, w)| g != w);
        if let Some(i) = bad {
            panic!(
                "{}: row {i}: got {:?}, want {:?}",
                stringify!($plan),
                got[i],
                want[i]
            );
        }
    }};
}

/// Reorders six rows; rows 1 and 2 keep their relative order, so the
/// first-occurrence tie-break picks the same value row.
fn shuffled<V: Copy>(v: &[V]) -> Vec<V> {
    [3, 0, 5, 1, 4, 2].iter().map(|&i| v[i]).collect()
}

fn all_ops<T: Half>() {
    init().expect("driver init");
    let device = Device::get(0).expect("device 0");
    let ctx = Context::new(&device).expect("context");
    let stream = Stream::new(&ctx).expect("stream");

    // Sum / mean: segment 0 has BIG rows, segment 1 none, segment 2 two rows;
    // the id 7 row gets no gradient.
    const BIG: usize = 70_000;
    let mut seg = vec![0i32; BIG];
    seg.extend([2, 2, 7]);
    let d_out = [7000.0f32, 5.0, 8.0];
    let mut sum_want = vec![7000.0f32; BIG];
    sum_want.extend([8.0, 8.0, 0.0]);
    let mut mean_want = vec![7000.0f32 / BIG as f32; BIG];
    mean_want.extend([4.0, 4.0, 0.0]);
    let rev_seg: Vec<i32> = seg.iter().rev().copied().collect();
    let rev = |v: &[f32]| v.iter().rev().copied().collect::<Vec<_>>();

    check!(
        ctx,
        stream,
        T,
        SegmentSumBackwardPlan,
        SegmentSumBackwardDescriptor,
        SegmentSumBackwardArgs,
        seg.clone(),
        d_out,
        [],
        sum_want.clone()
    );
    check!(
        ctx,
        stream,
        T,
        UnsortedSegmentSumBackwardPlan,
        UnsortedSegmentSumBackwardDescriptor,
        UnsortedSegmentSumBackwardArgs,
        rev_seg.clone(),
        d_out,
        [],
        rev(&sum_want)
    );
    check!(
        ctx,
        stream,
        T,
        SegmentMeanBackwardPlan,
        SegmentMeanBackwardDescriptor,
        SegmentMeanBackwardArgs,
        seg.clone(),
        d_out,
        [],
        mean_want.clone()
    );
    check!(
        ctx,
        stream,
        T,
        UnsortedSegmentMeanBackwardPlan,
        UnsortedSegmentMeanBackwardDescriptor,
        UnsortedSegmentMeanBackwardArgs,
        rev_seg.clone(),
        d_out,
        [],
        rev(&mean_want)
    );

    // Max / min: the two 4s tie and the first one takes the gradient.
    let seg = [0i32, 0, 0, 2, 2, 7];
    let x = [1.0f32, 4.0, 4.0, -3.0, -5.0, 9.0];
    let d_out = [2.0f32, 6.0, 3.0];
    let max_want = [0.0f32, 2.0, 0.0, 3.0, 0.0, 0.0];
    let min_want = [2.0f32, 0.0, 0.0, 0.0, 3.0, 0.0];

    check!(
        ctx,
        stream,
        T,
        SegmentMaxBackwardPlan,
        SegmentMaxBackwardDescriptor,
        SegmentMaxBackwardArgs,
        seg.to_vec(),
        d_out,
        [(input, x)],
        max_want.to_vec()
    );
    check!(
        ctx,
        stream,
        T,
        UnsortedSegmentMaxBackwardPlan,
        UnsortedSegmentMaxBackwardDescriptor,
        UnsortedSegmentMaxBackwardArgs,
        shuffled(&seg),
        d_out,
        [(input, shuffled(&x))],
        shuffled(&max_want)
    );
    check!(
        ctx,
        stream,
        T,
        SegmentMinBackwardPlan,
        SegmentMinBackwardDescriptor,
        SegmentMinBackwardArgs,
        seg.to_vec(),
        d_out,
        [(input, x)],
        min_want.to_vec()
    );
    check!(
        ctx,
        stream,
        T,
        UnsortedSegmentMinBackwardPlan,
        UnsortedSegmentMinBackwardDescriptor,
        UnsortedSegmentMinBackwardArgs,
        shuffled(&seg),
        d_out,
        [(input, shuffled(&x))],
        shuffled(&min_want)
    );

    // Prod: segment 0 is 0.5 * 256 * 256 = 32768, so row 0 has prod / x = 65536.
    let x = [0.5f32, 256.0, 256.0, -2.0, 4.0, 9.0];
    let prod = [32768.0f32, 1.0, -8.0];
    let d_out = [0.25f32, 5.0, 2.0];
    let want = [16384.0f32, 32.0, 32.0, 8.0, -4.0, 0.0];

    check!(
        ctx,
        stream,
        T,
        SegmentProdBackwardPlan,
        SegmentProdBackwardDescriptor,
        SegmentProdBackwardArgs,
        seg.to_vec(),
        d_out,
        [(input, x), (output, prod)],
        want.to_vec()
    );
    check!(
        ctx,
        stream,
        T,
        UnsortedSegmentProdBackwardPlan,
        UnsortedSegmentProdBackwardDescriptor,
        UnsortedSegmentProdBackwardArgs,
        shuffled(&seg),
        d_out,
        [(input, shuffled(&x)), (output, prod)],
        shuffled(&want)
    );
}

#[test]
fn segment_backward_f16() {
    all_ops::<f16>();
}

#[test]
fn segment_backward_bf16() {
    all_ops::<bf16>();
}
