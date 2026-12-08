// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP E3: the adaptive pool plans already take `f16` / `bf16`; this runs the 2-D and 3-D average and the 1-D, 2-D and
//! 3-D max forward passes in both (global pool of 1..=8, exact in both types).
#![cfg(feature = "cudnn")]
#![cfg(feature = "device-tests")]

use baracuda_driver::{Context, Device, DeviceBuffer, Stream, init};
use baracuda_kernels::{
    AdaptiveAvgPool2dPlan, AdaptiveAvgPool3dPlan, AdaptiveMaxPool1dPlan, AdaptiveMaxPool2dPlan,
    AdaptiveMaxPool3dPlan, AdaptivePool1dDescriptor, AdaptivePool1dFwArgs,
    AdaptivePool2dDescriptor, AdaptivePool2dFwArgs, AdaptivePool3dDescriptor, AdaptivePool3dFwArgs,
    ElementKind, PlanPreference, TensorMut, TensorRef, Workspace, contiguous_stride,
};
use half::{bf16, f16};

fn setup() -> (Context, Stream) {
    init().expect("driver init");
    let device = Device::get(0).expect("device 0");
    let ctx = Context::new(&device).expect("context");
    let stream = Stream::new(&ctx).expect("stream");
    (ctx, stream)
}

macro_rules! global_pool {
    ($ctx:ident, $stream:ident, $t:ty, $plan:ident, $args:ident, $desc:expr, $xs:expr, $ys:expr, $want:expr) => {{
        let x: Vec<$t> = (1..=8).map(|v| <$t>::from_f32(v as f32)).collect();
        let dev_x = DeviceBuffer::from_slice(&$ctx, &x).unwrap();
        let mut dev_y = DeviceBuffer::from_slice(&$ctx, &[<$t>::from_f32(0.0)]).unwrap();
        let plan = $plan::<$t>::select(&$stream, &$desc, PlanPreference::default()).unwrap();
        plan.run_fw(
            &$stream,
            Workspace::None,
            $args {
                x: TensorRef::new(dev_x.as_slice(), $xs, contiguous_stride($xs)).unwrap(),
                y: TensorMut::new(dev_y.as_slice_mut(), $ys, contiguous_stride($ys)).unwrap(),
            },
        )
        .unwrap();
        $stream.synchronize().unwrap();
        let mut got = [<$t>::from_f32(0.0)];
        dev_y.copy_to_host(&mut got).unwrap();
        assert_eq!(got[0], <$t>::from_f32($want), stringify!($plan));
    }};
}

macro_rules! every_pool {
    ($name:ident, $t:ty, $e:expr) => {
        #[test]
        fn $name() {
            let (ctx, stream) = setup();
            let e = $e;
            let d1 = AdaptivePool1dDescriptor::new(1, 1, 8, 1, e);
            let d2 = AdaptivePool2dDescriptor::new(1, 1, 2, 4, 1, 1, e);
            let d3 = AdaptivePool3dDescriptor::new(1, 1, 2, 2, 2, 1, 1, 1, e);
            global_pool!(
                ctx,
                stream,
                $t,
                AdaptiveAvgPool2dPlan,
                AdaptivePool2dFwArgs,
                d2,
                [1, 1, 2, 4],
                [1, 1, 1, 1],
                4.5
            );
            global_pool!(
                ctx,
                stream,
                $t,
                AdaptiveAvgPool3dPlan,
                AdaptivePool3dFwArgs,
                d3,
                [1, 1, 2, 2, 2],
                [1, 1, 1, 1, 1],
                4.5
            );
            global_pool!(
                ctx,
                stream,
                $t,
                AdaptiveMaxPool1dPlan,
                AdaptivePool1dFwArgs,
                d1,
                [1, 1, 8],
                [1, 1, 1],
                8.0
            );
            global_pool!(
                ctx,
                stream,
                $t,
                AdaptiveMaxPool2dPlan,
                AdaptivePool2dFwArgs,
                d2,
                [1, 1, 2, 4],
                [1, 1, 1, 1],
                8.0
            );
            global_pool!(
                ctx,
                stream,
                $t,
                AdaptiveMaxPool3dPlan,
                AdaptivePool3dFwArgs,
                d3,
                [1, 1, 2, 2, 2],
                [1, 1, 1, 1, 1],
                8.0
            );
        }
    };
}

every_pool!(adaptive_pools_f16, f16, ElementKind::F16);
every_pool!(adaptive_pools_bf16, bf16, ElementKind::Bf16);
