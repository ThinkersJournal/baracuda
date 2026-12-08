// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP E3: `f16` / `bf16` for the five unsorted segment forward plans. The
//! long segment sums ones past the point where a half running sum stops growing
//! (2048 in `f16`, 256 in `bf16`), so a kernel that accumulates in half fails.
#![cfg(feature = "device-tests")]

use baracuda_driver::{Context, Device, DeviceBuffer, Stream, init};
use baracuda_kernels::{
    Element, KernelDtype, PlanPreference, TensorMut, TensorRef, UnsortedSegmentMaxArgs,
    UnsortedSegmentMaxDescriptor, UnsortedSegmentMaxPlan, UnsortedSegmentMeanArgs,
    UnsortedSegmentMeanDescriptor, UnsortedSegmentMeanPlan, UnsortedSegmentMinArgs,
    UnsortedSegmentMinDescriptor, UnsortedSegmentMinPlan, UnsortedSegmentProdArgs,
    UnsortedSegmentProdDescriptor, UnsortedSegmentProdPlan, UnsortedSegmentSumArgs,
    UnsortedSegmentSumDescriptor, UnsortedSegmentSumPlan, Workspace, contiguous_stride,
};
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

const LONG: usize = 4096;

macro_rules! run_op {
    ($ctx:ident, $stream:ident, $t:ty, $plan:ident, $desc:ident, $args:ident, $input:ident, $seg:ident, $want:expr) => {{
        let n = $seg.len() as i32;
        let dev_in = DeviceBuffer::from_slice(&$ctx, &$input).unwrap();
        let dev_seg = DeviceBuffer::from_slice(&$ctx, &$seg).unwrap();
        // 99 is not a result of any op here, so an unwritten cell fails.
        let mut dev_out = DeviceBuffer::from_slice(&$ctx, &[<$t>::of(99.0); 3]).unwrap();
        let desc = $desc {
            num_inputs: n,
            embedding_dim: 1,
            num_segments: 3,
            element: <$t as KernelDtype>::KIND,
        };
        let plan = $plan::<$t>::select(&$stream, &desc, PlanPreference::default()).unwrap();
        // Non-zero bytes: the plan must initialise its own accumulator.
        let mut ws = DeviceBuffer::from_slice(&$ctx, &vec![0x5au8; plan.workspace_size()]).unwrap();
        plan.run(
            &$stream,
            Workspace::Borrowed(ws.as_slice_mut()),
            $args::<$t> {
                input: TensorRef::new(dev_in.as_slice(), [n, 1], contiguous_stride([n, 1]))
                    .unwrap(),
                segment_ids: TensorRef::new(dev_seg.as_slice(), [n], contiguous_stride([n]))
                    .unwrap(),
                output: TensorMut::new(dev_out.as_slice_mut(), [3, 1], contiguous_stride([3, 1]))
                    .unwrap(),
            },
        )
        .unwrap();
        $stream.synchronize().unwrap();
        let mut got = [<$t>::of(0.0); 3];
        dev_out.copy_to_host(&mut got).unwrap();
        let want: [f32; 3] = $want;
        assert_eq!(got, want.map(<$t>::of), stringify!($plan));
    }};
}

fn all_ops<T: Half>() {
    init().expect("driver init");
    let device = Device::get(0).expect("device 0");
    let ctx = Context::new(&device).expect("context");
    let stream = Stream::new(&ctx).expect("stream");

    // Segment 0: LONG ones. Segment 1: empty. Segment 2: -3, 2, split around
    // the ones so the ids are not sorted. The id 7 row is dropped.
    let mut seg = vec![2i32, 7];
    let mut input = vec![T::of(-3.0), T::of(50.0)];
    seg.extend(vec![0i32; LONG]);
    input.extend(vec![T::of(1.0); LONG]);
    seg.push(2);
    input.push(T::of(2.0));

    run_op!(
        ctx,
        stream,
        T,
        UnsortedSegmentSumPlan,
        UnsortedSegmentSumDescriptor,
        UnsortedSegmentSumArgs,
        input,
        seg,
        [LONG as f32, 0.0, -1.0]
    );
    run_op!(
        ctx,
        stream,
        T,
        UnsortedSegmentMeanPlan,
        UnsortedSegmentMeanDescriptor,
        UnsortedSegmentMeanArgs,
        input,
        seg,
        [1.0, 0.0, -0.5]
    );
    run_op!(
        ctx,
        stream,
        T,
        UnsortedSegmentMaxPlan,
        UnsortedSegmentMaxDescriptor,
        UnsortedSegmentMaxArgs,
        input,
        seg,
        [1.0, f32::NEG_INFINITY, 2.0]
    );
    run_op!(
        ctx,
        stream,
        T,
        UnsortedSegmentMinPlan,
        UnsortedSegmentMinDescriptor,
        UnsortedSegmentMinArgs,
        input,
        seg,
        [1.0, f32::INFINITY, -3.0]
    );
    run_op!(
        ctx,
        stream,
        T,
        UnsortedSegmentProdPlan,
        UnsortedSegmentProdDescriptor,
        UnsortedSegmentProdArgs,
        input,
        seg,
        [1.0, 1.0, -6.0]
    );
}

#[test]
fn unsorted_segment_f16() {
    all_ops::<f16>();
}

#[test]
fn unsorted_segment_bf16() {
    all_ops::<bf16>();
}
