// SPDX-License-Identifier: MIT OR Apache-2.0
//! Indexed BF16 matrix-vector multiply on the device. The inputs are small
//! integers, so every product and sum is exact in f32 and the comparison with
//! the host model is bit for bit, whatever the summation order.
#![cfg(feature = "device-tests")]

use baracuda_driver::{Context, Device, DeviceBuffer, Stream, init};
use baracuda_kernels::{
    GgufMmvqIndexedArgs, GgufMmvqIndexedDescriptor, GgufMmvqIndexedPlan, PlanPreference, TensorMut,
    TensorRef, contiguous_stride,
};
use half::bf16;

fn setup() -> (Context, Stream) {
    init().expect("driver init");
    let device = Device::get(0).expect("device 0");
    let ctx = Context::new(&device).expect("context");
    let stream = Stream::new(&ctx).expect("stream");
    (ctx, stream)
}

/// Run `ids.len()` rows against a stack of `n_stack` weights and compare with
/// the host model.
fn check(n_stack: i32, n_rows: i32, n_cols: i32, ids: Vec<u32>) {
    let (ctx, stream) = setup();
    let n_dispatch = ids.len() as i32;
    let weight_len = (n_stack * n_rows * n_cols) as usize;
    // One spare element: callers may pad the stack to a whole u32.
    let weights: Vec<f32> = (0..weight_len + 1)
        .map(|i| ((i * 7 + i / 11) % 17) as f32 - 8.0)
        .collect();
    let x: Vec<f32> = (0..(n_dispatch * n_cols) as usize)
        .map(|i| ((i * 5 + i / 13) % 9) as f32 - 4.0)
        .collect();
    let host_w: Vec<bf16> = weights.iter().map(|&v| bf16::from_f32(v)).collect();

    let dev_w = DeviceBuffer::from_slice(&ctx, &host_w).expect("up w");
    let dev_x = DeviceBuffer::from_slice(&ctx, &x).expect("up x");
    let dev_ids = DeviceBuffer::from_slice(&ctx, &ids).expect("up ids");
    let mut dev_out: DeviceBuffer<f32> =
        DeviceBuffer::zeros(&ctx, (n_dispatch * n_rows) as usize).expect("alloc out");

    let desc = GgufMmvqIndexedDescriptor {
        n_stack,
        n_rows,
        n_cols,
        n_dispatch,
    };
    let plan =
        GgufMmvqIndexedPlan::select(&stream, &desc, PlanPreference::default()).expect("select");
    let w_len = host_w.len() as i32;
    let args = GgufMmvqIndexedArgs {
        weights: TensorRef::new(dev_w.as_slice(), [w_len], [1]).unwrap(),
        activations: TensorRef::new(
            dev_x.as_slice(),
            [n_dispatch, n_cols],
            contiguous_stride([n_dispatch, n_cols]),
        )
        .unwrap(),
        ids: TensorRef::new(dev_ids.as_slice(), [n_dispatch], [1]).unwrap(),
        output: TensorMut::new(
            dev_out.as_slice_mut(),
            [n_dispatch, n_rows],
            contiguous_stride([n_dispatch, n_rows]),
        )
        .unwrap(),
    };
    plan.run(&stream, args).expect("run");
    stream.synchronize().expect("sync");

    let mut got = vec![0f32; (n_dispatch * n_rows) as usize];
    dev_out.copy_to_host(&mut got).expect("dl");
    let (n, k) = (n_rows as usize, n_cols as usize);
    for (r, &id) in ids.iter().enumerate() {
        for row in 0..n {
            let g = got[r * n + row];
            if id >= n_stack as u32 {
                assert!(g.is_nan(), "row {r} id {id}: got {g}, expected NaN");
                continue;
            }
            let base = (id as usize * n + row) * k;
            let e: f32 = (0..k).map(|c| weights[base + c] * x[r * k + c]).sum();
            assert_eq!(g, e, "row {r} id {id} output {row}");
        }
    }
}

#[test]
fn each_row_uses_its_own_weight() {
    // 70 columns: two full warp strides and a remainder.
    check(3, 5, 70, vec![2, 0, 1, 1, 2, 0, 0]);
}

#[test]
fn fewer_columns_than_a_warp() {
    check(2, 9, 3, vec![1, 0, 1]);
}

#[test]
fn an_id_past_the_stack_gives_a_nan_row() {
    check(2, 4, 64, vec![0, 2, 1, u32::MAX]);
}

#[test]
fn more_rows_than_one_grid_dimension() {
    let ids = (0..70_000u32).map(|r| r % 3).collect();
    check(3, 2, 5, ids);
}
