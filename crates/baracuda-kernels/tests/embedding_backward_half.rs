// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP E3: `f16` / `bf16` for the three embedding backward plans. Every value and partial sum is exact in both types, so
//! the comparison is equality whatever order the atomics run in.
#![cfg(feature = "device-tests")]

use baracuda_driver::{Context, Device, DeviceBuffer, Stream, init};
use baracuda_kernels::{
    Element, EmbeddingBackwardArgs, EmbeddingBackwardDescriptor, EmbeddingBackwardPlan,
    EmbeddingBagBackwardArgs, EmbeddingBagBackwardDescriptor, EmbeddingBagBackwardPlan,
    EmbeddingBagMaxBackwardArgs, EmbeddingBagMaxBackwardDescriptor, EmbeddingBagMaxBackwardPlan,
    EmbeddingBagMode, IndexElement, PlanPreference, TensorMut, TensorRef, Workspace,
    contiguous_stride,
};
use baracuda_types::DeviceRepr;
use half::{bf16, f16};

const V: usize = 4;
const D: usize = 300; // more than one 256-thread block, and neighbouring 16-bit cells share a CAS word

fn setup() -> (Context, Stream) {
    init().expect("driver init");
    let device = Device::get(0).expect("device 0");
    let ctx = Context::new(&device).expect("context");
    let stream = Stream::new(&ctx).expect("stream");
    (ctx, stream)
}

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

/// Upstream gradient value of row `n`, column `d`: a small multiple of 0.5, divisible by 2 for the mean case.
fn g(n: usize, d: usize) -> f32 {
    ((n + d) % 5) as f32 * 2.0 - 3.0
}

fn plain<T: Half, I: IndexElement + DeviceRepr + Copy>(idx_of: fn(i64) -> I) {
    let (ctx, stream) = setup();
    // 1 repeats (accumulation), 2 is the padding row, -1 and V are out of range.
    let idx: [i64; 6] = [1, 1, 2, 3, -1, V as i64];
    let n = idx.len();
    let dout: Vec<T> = (0..n * D).map(|i| T::of(g(i / D, i % D))).collect();
    let mut want = vec![0f32; V * D];
    for (row, &k) in idx.iter().enumerate() {
        if k == 2 || k < 0 || k >= V as i64 {
            continue;
        }
        for d in 0..D {
            want[k as usize * D + d] += g(row, d);
        }
    }
    let host_idx: Vec<I> = idx.iter().map(|&k| idx_of(k)).collect();
    let dev_dout = DeviceBuffer::from_slice(&ctx, &dout).unwrap();
    let dev_idx = DeviceBuffer::from_slice(&ctx, &host_idx).unwrap();
    let mut dev_dw = DeviceBuffer::from_slice(&ctx, &vec![T::of(0.0); V * D]).unwrap();
    let desc = EmbeddingBackwardDescriptor {
        num_embeddings: V as i32,
        embedding_dim: D as i32,
        num_indices: n as i32,
        padding_idx: Some(2),
        element: T::KIND,
    };
    let plan =
        EmbeddingBackwardPlan::<T>::select(&stream, &desc, PlanPreference::default()).unwrap();
    let (s2, s1, sw) = ([n as i32, D as i32], [n as i32], [V as i32, D as i32]);
    plan.run(
        &stream,
        Workspace::None,
        EmbeddingBackwardArgs::<T, I> {
            dout: TensorRef::new(dev_dout.as_slice(), s2, contiguous_stride(s2)).unwrap(),
            indices: TensorRef::new(dev_idx.as_slice(), s1, contiguous_stride(s1)).unwrap(),
            dweight: TensorMut::new(dev_dw.as_slice_mut(), sw, contiguous_stride(sw)).unwrap(),
        },
    )
    .unwrap();
    stream.synchronize().unwrap();
    let mut got = vec![T::of(0.0); V * D];
    dev_dw.copy_to_host(&mut got).unwrap();
    assert_eq!(got, want.iter().map(|&v| T::of(v)).collect::<Vec<_>>());
}

fn bag<T: Half, I: IndexElement + DeviceRepr + Copy>(mode: EmbeddingBagMode, idx_of: fn(i64) -> I) {
    let (ctx, stream) = setup();
    // Bags [0, 0], [1, 3] and an empty one.
    let idx: [i64; 4] = [0, 0, 1, 3];
    let offsets: [i32; 3] = [0, 2, 4];
    let bags = offsets.len();
    let dout: Vec<T> = (0..bags * D).map(|i| T::of(g(i / D, i % D))).collect();
    let mut want = vec![0f32; V * D];
    for (k, &row) in idx.iter().enumerate() {
        let b = k / 2;
        let scale = match mode {
            EmbeddingBagMode::Mean => 0.5,
            _ => 1.0,
        };
        for d in 0..D {
            want[row as usize * D + d] += g(b, d) * scale;
        }
    }
    let host_idx: Vec<I> = idx.iter().map(|&k| idx_of(k)).collect();
    let dev_dout = DeviceBuffer::from_slice(&ctx, &dout).unwrap();
    let dev_idx = DeviceBuffer::from_slice(&ctx, &host_idx).unwrap();
    let dev_off = DeviceBuffer::from_slice(&ctx, &offsets).unwrap();
    let mut dev_dw = DeviceBuffer::from_slice(&ctx, &vec![T::of(0.0); V * D]).unwrap();
    let desc = EmbeddingBagBackwardDescriptor {
        num_embeddings: V as i32,
        embedding_dim: D as i32,
        num_bags: bags as i32,
        total_indices: idx.len() as i32,
        mode,
        padding_idx: None,
        element: T::KIND,
    };
    let plan =
        EmbeddingBagBackwardPlan::<T>::select(&stream, &desc, PlanPreference::default()).unwrap();
    let (s2, si, so, sw) = (
        [bags as i32, D as i32],
        [idx.len() as i32],
        [bags as i32],
        [V as i32, D as i32],
    );
    plan.run(
        &stream,
        Workspace::None,
        EmbeddingBagBackwardArgs::<T, I> {
            dout: TensorRef::new(dev_dout.as_slice(), s2, contiguous_stride(s2)).unwrap(),
            indices: TensorRef::new(dev_idx.as_slice(), si, contiguous_stride(si)).unwrap(),
            offsets: TensorRef::new(dev_off.as_slice(), so, contiguous_stride(so)).unwrap(),
            dweight: TensorMut::new(dev_dw.as_slice_mut(), sw, contiguous_stride(sw)).unwrap(),
        },
    )
    .unwrap();
    stream.synchronize().unwrap();
    let mut got = vec![T::of(0.0); V * D];
    dev_dw.copy_to_host(&mut got).unwrap();
    assert_eq!(got, want.iter().map(|&v| T::of(v)).collect::<Vec<_>>());
}

fn bag_max<T: Half>() {
    let (ctx, stream) = setup();
    let bags = 3;
    // Row 1 wins in two bags (accumulation); -1 marks an empty bag.
    let winner = [1i32, 1, -1];
    let out_index: Vec<i32> = (0..bags * D).map(|i| winner[i / D]).collect();
    let dout: Vec<T> = (0..bags * D).map(|i| T::of(g(i / D, i % D))).collect();
    let mut want = vec![0f32; V * D];
    for d in 0..D {
        want[D + d] = g(0, d) + g(1, d);
    }
    let dev_dout = DeviceBuffer::from_slice(&ctx, &dout).unwrap();
    let dev_oi = DeviceBuffer::from_slice(&ctx, &out_index).unwrap();
    let mut dev_dw = DeviceBuffer::from_slice(&ctx, &vec![T::of(0.0); V * D]).unwrap();
    let desc = EmbeddingBagMaxBackwardDescriptor {
        num_embeddings: V as i32,
        embedding_dim: D as i32,
        num_bags: bags as i32,
        element: T::KIND,
    };
    let plan = EmbeddingBagMaxBackwardPlan::<T>::select(&stream, &desc, PlanPreference::default())
        .unwrap();
    let (s2, sw) = ([bags as i32, D as i32], [V as i32, D as i32]);
    plan.run(
        &stream,
        Workspace::None,
        EmbeddingBagMaxBackwardArgs::<T> {
            dout: TensorRef::new(dev_dout.as_slice(), s2, contiguous_stride(s2)).unwrap(),
            output_index: TensorRef::new(dev_oi.as_slice(), s2, contiguous_stride(s2)).unwrap(),
            dweight: TensorMut::new(dev_dw.as_slice_mut(), sw, contiguous_stride(sw)).unwrap(),
        },
    )
    .unwrap();
    stream.synchronize().unwrap();
    let mut got = vec![T::of(0.0); V * D];
    dev_dw.copy_to_host(&mut got).unwrap();
    assert_eq!(got, want.iter().map(|&v| T::of(v)).collect::<Vec<_>>());
}

#[test]
fn embedding_backward_half() {
    plain::<f16, i32>(|k| k as i32);
    plain::<f16, i64>(|k| k);
    plain::<bf16, i32>(|k| k as i32);
    plain::<bf16, i64>(|k| k);
}

#[test]
fn embedding_bag_backward_half() {
    for mode in [EmbeddingBagMode::Sum, EmbeddingBagMode::Mean] {
        bag::<f16, i32>(mode, |k| k as i32);
        bag::<f16, i64>(mode, |k| k);
        bag::<bf16, i32>(mode, |k| k as i32);
        bag::<bf16, i64>(mode, |k| k);
    }
}

#[test]
fn embedding_bag_max_backward_half() {
    bag_max::<f16>();
    bag_max::<bf16>();
}
