// SPDX-License-Identifier: MIT OR Apache-2.0
//! Real-GPU test: `IndexBoundsPlan`, the device-side bounds check (ROADMAP E4).
//!
//! The indexing plans skip an out-of-range index and cannot raise; `IndexBoundsPlan` counts such
//! values into a device word and `check` turns a non-zero count into `Error::IndexOutOfRange`.
//! Pinned here: the exact count (negative, `== bound`, huge, i32 and i64), zero for an in-range
//! buffer, `clear = false` accumulating across buffers, `clear = true` resetting, an empty buffer,
//! a buffer past one grid stride, and the end-to-end pairing with `IndexSelectPlan` (the select
//! still skips the cell; the check reports it).
#![cfg(feature = "device-tests")]

use baracuda_driver::{Context, Device, DeviceBuffer, Stream, init};
use baracuda_kernels::{
    ElementKind, Error, GatherArgs, GatherBackwardArgs, GatherBackwardDescriptor,
    GatherBackwardPlan, GatherDescriptor, GatherPlan, IndexAddArgs, IndexAddDescriptor,
    IndexAddPlan, IndexBoundsArgs, IndexBoundsPlan, IndexElement, IndexSelectArgs,
    IndexSelectBackwardArgs, IndexSelectBackwardDescriptor, IndexSelectBackwardPlan,
    IndexSelectDescriptor, IndexSelectPlan, PlanPreference, ScatterAddArgs, ScatterAddDescriptor,
    ScatterAddPlan, ScatterArgs, ScatterDescriptor, ScatterPlan, TensorMut, TensorRef, Workspace,
    contiguous_stride,
};

fn setup() -> (Context, Stream) {
    init().expect("driver init");
    let ctx = Context::new(&Device::get(0).expect("device 0")).expect("context");
    let stream = Stream::new(&ctx).expect("stream");
    (ctx, stream)
}

/// Enqueue one check of `idx` against `bound` onto `flag`.
fn enqueue<I: IndexElement + Copy>(
    ctx: &Context,
    stream: &Stream,
    flag: &mut DeviceBuffer<u32>,
    bound: i64,
    idx: &[I],
    clear: bool,
) {
    let didx = DeviceBuffer::from_slice(ctx, idx).unwrap();
    let n = idx.len() as i32;
    IndexBoundsPlan::new(bound)
        .unwrap()
        .run(
            stream,
            flag,
            IndexBoundsArgs::<I> {
                index: TensorRef::new(didx.as_slice(), [n], contiguous_stride([n])).unwrap(),
                clear,
            },
        )
        .expect("run");
    stream.synchronize().unwrap();
}

fn count(stream: &Stream, flag: &DeviceBuffer<u32>) -> u32 {
    match IndexBoundsPlan::check(stream, flag) {
        Ok(()) => 0,
        Err(Error::IndexOutOfRange { count, first: None }) => count,
        Err(e) => panic!("unexpected error {e:?}"),
    }
}

/// Enqueue one locating check of `idx` onto the two-word `flag`, then read `(count, first)`.
fn locate<I: IndexElement + Copy>(
    ctx: &Context,
    stream: &Stream,
    flag: &mut DeviceBuffer<u32>,
    bound: i64,
    idx: &[I],
    clear: bool,
) -> (u32, Option<u64>) {
    let didx = DeviceBuffer::from_slice(ctx, idx).unwrap();
    let n = idx.len() as i32;
    IndexBoundsPlan::new(bound)
        .unwrap()
        .run_locating(
            stream,
            flag,
            IndexBoundsArgs::<I> {
                index: TensorRef::new(didx.as_slice(), [n], contiguous_stride([n])).unwrap(),
                clear,
            },
        )
        .expect("run_locating");
    match IndexBoundsPlan::check_located(stream, flag) {
        Ok(()) => (0, None),
        Err(Error::IndexOutOfRange { count, first }) => (count, first),
        Err(e) => panic!("unexpected error {e:?}"),
    }
}

/// ROADMAP E4c: the first out-of-range position is named, including position 0, and `clear`
/// resets it.
#[test]
fn locating_names_the_first_position() {
    let (ctx, stream) = setup();
    let mut flag = DeviceBuffer::from_slice(&ctx, &[7u32, 7]).unwrap();
    let f = &mut flag;
    assert_eq!(
        locate(&ctx, &stream, f, 5, &[0i32, 4, -1, 2, 5], true),
        (2, Some(2))
    );
    assert_eq!(
        locate(&ctx, &stream, f, 5, &[5i32, 0, 9], true),
        (2, Some(0))
    );
    assert_eq!(locate(&ctx, &stream, f, 5, &[0i32, 1], true), (0, None));
    assert_eq!(
        locate(&ctx, &stream, f, 5, &[0i64, 1, (1i64 << 32) + 1], true),
        (1, Some(2))
    );
    // accumulating keeps the smallest position of either buffer
    assert_eq!(locate(&ctx, &stream, f, 5, &[0i32, 9], false), (2, Some(1)));
    assert_eq!(
        locate(&ctx, &stream, f, 5, &[0i32, 1, 2, 9], false),
        (3, Some(1))
    );
}

/// Past one grid stride, where many threads race and a later position may be written first.
#[test]
fn locating_finds_the_smallest_in_a_large_buffer() {
    let (ctx, stream) = setup();
    let mut flag = DeviceBuffer::from_slice(&ctx, &[0u32, 0]).unwrap();
    let n = 2_000_000usize;
    let mut idx = vec![0i32; n];
    for k in (777_777..n).step_by(1009) {
        idx[k] = -1;
    }
    let expect = (777_777..n).step_by(1009).count() as u32;
    assert_eq!(
        locate(&ctx, &stream, &mut flag, 100, &idx, true),
        (expect, Some(777_777))
    );
}

#[test]
fn locating_needs_two_words() {
    let (ctx, stream) = setup();
    let flag = DeviceBuffer::from_slice(&ctx, &[0u32]).unwrap();
    assert!(matches!(
        IndexBoundsPlan::check_located(&stream, &flag),
        Err(Error::BufferTooSmall { needed: 2, got: 1 })
    ));
}

#[test]
fn counts_exact_i32() {
    let (ctx, stream) = setup();
    let mut flag = DeviceBuffer::from_slice(&ctx, &[7u32]).unwrap();
    // bound 5: -1, 5, 6, i32::MAX, i32::MIN are out; 0..=4 are in.
    let idx = [0i32, -1, 4, 5, 2, 6, i32::MAX, 1, i32::MIN, 3];
    enqueue(&ctx, &stream, &mut flag, 5, &idx, true);
    assert_eq!(count(&stream, &flag), 5);
}

#[test]
fn counts_exact_i64() {
    let (ctx, stream) = setup();
    let mut flag = DeviceBuffer::from_slice(&ctx, &[0u32]).unwrap();
    // an i64 value that wraps to a valid i32 must still be out of range.
    let idx = [0i64, 4, (1i64 << 32) + 1, -1, i64::MAX, i64::MIN, 3, 5];
    enqueue(&ctx, &stream, &mut flag, 5, &idx, true);
    assert_eq!(count(&stream, &flag), 5);
}

#[test]
fn in_range_is_ok_and_empty_is_ok() {
    let (ctx, stream) = setup();
    let mut flag = DeviceBuffer::from_slice(&ctx, &[9u32]).unwrap();
    enqueue(&ctx, &stream, &mut flag, 4, &[0i32, 1, 2, 3, 3, 0], true);
    IndexBoundsPlan::check(&stream, &flag).expect("all in range");
    enqueue::<i32>(&ctx, &stream, &mut flag, 4, &[], true);
    IndexBoundsPlan::check(&stream, &flag).expect("empty");
}

#[test]
fn accumulates_without_clear_and_resets_with_clear() {
    let (ctx, stream) = setup();
    let mut flag = DeviceBuffer::from_slice(&ctx, &[0u32]).unwrap();
    enqueue(&ctx, &stream, &mut flag, 3, &[0i32, 3, 9], true);
    enqueue(&ctx, &stream, &mut flag, 3, &[-2i64, 1], false);
    assert_eq!(count(&stream, &flag), 3);
    enqueue(&ctx, &stream, &mut flag, 3, &[0i32, 1], true);
    assert_eq!(count(&stream, &flag), 0);
}

#[test]
fn large_buffer_past_one_grid_stride() {
    let (ctx, stream) = setup();
    let mut flag = DeviceBuffer::from_slice(&ctx, &[0u32]).unwrap();
    let n = 2_000_000usize;
    let mut idx: Vec<i32> = (0..n).map(|i| (i % 100) as i32).collect();
    for k in (0..n).step_by(7919) {
        idx[k] = 100; // == bound
    }
    let expect = (0..n).step_by(7919).count() as u32;
    enqueue(&ctx, &stream, &mut flag, 100, &idx, true);
    assert_eq!(count(&stream, &flag), expect);
}

#[test]
fn pairs_with_index_select() {
    let (ctx, stream) = setup();
    let src: Vec<f32> = (0..12).map(|i| i as f32).collect(); // [4, 3]
    let idx = [1i32, 9, 3, -1];
    let dsrc = DeviceBuffer::from_slice(&ctx, &src).unwrap();
    let didx = DeviceBuffer::from_slice(&ctx, &idx).unwrap();
    let mut dout = DeviceBuffer::from_slice(&ctx, &[-7.0f32; 12]).unwrap();
    let out_shape = [4, 3];
    let desc = IndexSelectDescriptor {
        out_shape,
        select_dim: 0,
        src_dim_size: 4,
        element: ElementKind::F32,
    };
    let plan = IndexSelectPlan::<f32, 2>::select(&stream, &desc, PlanPreference::default())
        .expect("select");
    plan.run(
        &stream,
        Workspace::None,
        IndexSelectArgs::<f32, 2, i32> {
            src: TensorRef::new(dsrc.as_slice(), [4, 3], contiguous_stride([4, 3])).unwrap(),
            idx: TensorRef::new(didx.as_slice(), [4], contiguous_stride([4])).unwrap(),
            out: TensorMut::new(dout.as_slice_mut(), out_shape, contiguous_stride(out_shape))
                .unwrap(),
        },
    )
    .expect("run");
    let mut flag = DeviceBuffer::from_slice(&ctx, &[0u32]).unwrap();
    enqueue(&ctx, &stream, &mut flag, 4, &idx, true);
    assert_eq!(count(&stream, &flag), 2, "the 9 and the -1");
    let mut got = vec![0f32; 12];
    dout.copy_to_host(&mut got).unwrap();
    assert_eq!(&got[0..3], &[3.0, 4.0, 5.0]); // row 1
    assert_eq!(&got[3..6], &[-7.0; 3], "skipped cell untouched");
    assert_eq!(&got[6..9], &[9.0, 10.0, 11.0]); // row 3
    assert_eq!(&got[9..12], &[-7.0; 3], "skipped cell untouched");
}

/// ROADMAP E4b: the select launch itself counts the cells it skips, and the word is sticky.
#[test]
fn index_select_run_checked_counts_skipped_cells() {
    let (ctx, stream) = setup();
    let src: Vec<f32> = (0..12).map(|i| i as f32).collect(); // [4, 3]
    let dsrc = DeviceBuffer::from_slice(&ctx, &src).unwrap();
    let mut dout = DeviceBuffer::from_slice(&ctx, &[-7.0f32; 12]).unwrap();
    let mut flag = DeviceBuffer::from_slice(&ctx, &[0u32]).unwrap();
    let out_shape = [4, 3];
    let desc = IndexSelectDescriptor {
        out_shape,
        select_dim: 0,
        src_dim_size: 4,
        element: ElementKind::F32,
    };
    let plan = IndexSelectPlan::<f32, 2>::select(&stream, &desc, PlanPreference::default())
        .expect("select");
    let mut launch = |idx: [i64; 4], flag: &mut DeviceBuffer<u32>| {
        let didx = DeviceBuffer::from_slice(&ctx, &idx).unwrap();
        plan.run_checked(
            &stream,
            Workspace::None,
            IndexSelectArgs::<f32, 2, i64> {
                src: TensorRef::new(dsrc.as_slice(), [4, 3], contiguous_stride([4, 3])).unwrap(),
                idx: TensorRef::new(didx.as_slice(), [4], contiguous_stride([4])).unwrap(),
                out: TensorMut::new(dout.as_slice_mut(), out_shape, contiguous_stride(out_shape))
                    .unwrap(),
            },
            flag,
        )
        .expect("run_checked");
        stream.synchronize().unwrap();
    };
    launch([0, 1, 2, 3], &mut flag);
    assert_eq!(count(&stream, &flag), 0, "all in range");
    launch([1, 9, 3, -1], &mut flag);
    assert_eq!(count(&stream, &flag), 6, "two skipped rows of three cells");
    launch([0, 1, 2, 4], &mut flag);
    assert_eq!(count(&stream, &flag), 9, "sticky across launches");
}

/// ROADMAP E4b: the gather launch itself counts the cells it skips, and the word is sticky.
#[test]
fn gather_run_checked_counts_skipped_cells() {
    let (ctx, stream) = setup();
    let src: Vec<f32> = (0..12).map(|i| i as f32).collect(); // [4, 3]
    let dsrc = DeviceBuffer::from_slice(&ctx, &src).unwrap();
    let mut dout = DeviceBuffer::from_slice(&ctx, &[-7.0f32; 6]).unwrap();
    let mut flag = DeviceBuffer::from_slice(&ctx, &[0u32]).unwrap();
    let out_shape = [2, 3];
    let desc = GatherDescriptor {
        out_shape,
        gather_dim: 0,
        src_dim_size: 4,
        element: ElementKind::F32,
    };
    let plan =
        GatherPlan::<f32, 2>::select(&stream, &desc, PlanPreference::default()).expect("select");
    let mut launch = |idx: [i32; 6], flag: &mut DeviceBuffer<u32>| {
        let didx = DeviceBuffer::from_slice(&ctx, &idx).unwrap();
        plan.run_checked(
            &stream,
            Workspace::None,
            GatherArgs::<f32, 2, i32> {
                src: TensorRef::new(dsrc.as_slice(), [4, 3], contiguous_stride([4, 3])).unwrap(),
                index: TensorRef::new(didx.as_slice(), [2, 3], contiguous_stride([2, 3])).unwrap(),
                out: TensorMut::new(dout.as_slice_mut(), out_shape, contiguous_stride(out_shape))
                    .unwrap(),
            },
            flag,
        )
        .expect("run_checked");
        stream.synchronize().unwrap();
    };
    launch([0, 1, 2, 3, 0, 1], &mut flag);
    assert_eq!(count(&stream, &flag), 0, "all in range");
    launch([0, 9, 2, -1, 0, 4], &mut flag);
    assert_eq!(count(&stream, &flag), 3, "9, -1 and 4 are out of range");
    launch([0, 9, 2, 3, 0, 1], &mut flag);
    assert_eq!(count(&stream, &flag), 4, "sticky across launches");
}

/// ROADMAP E4b: the scatter_add launch itself counts the updates it skips, and the word is sticky.
#[test]
fn scatter_add_run_checked_counts_skipped_cells() {
    let (ctx, stream) = setup();
    let upd: Vec<f32> = (0..6).map(|i| i as f32 + 1.0).collect(); // [2, 3]
    let dupd = DeviceBuffer::from_slice(&ctx, &upd).unwrap();
    let mut dout = DeviceBuffer::from_slice(&ctx, &[0.0f32; 12]).unwrap(); // [4, 3]
    let mut flag = DeviceBuffer::from_slice(&ctx, &[0u32]).unwrap();
    let desc = ScatterAddDescriptor {
        upd_shape: [2, 3],
        scatter_dim: 0,
        out_dim_size: 4,
        element: ElementKind::F32,
    };
    let plan = ScatterAddPlan::<f32, 2>::select(&stream, &desc, PlanPreference::default())
        .expect("select");
    let mut launch = |idx: [i32; 6], flag: &mut DeviceBuffer<u32>| {
        let didx = DeviceBuffer::from_slice(&ctx, &idx).unwrap();
        plan.run_checked(
            &stream,
            Workspace::None,
            ScatterAddArgs::<f32, 2, i32> {
                updates: TensorRef::new(dupd.as_slice(), [2, 3], contiguous_stride([2, 3]))
                    .unwrap(),
                index: TensorRef::new(didx.as_slice(), [2, 3], contiguous_stride([2, 3])).unwrap(),
                out: TensorMut::new(dout.as_slice_mut(), [4, 3], contiguous_stride([4, 3]))
                    .unwrap(),
            },
            flag,
        )
        .expect("run_checked");
        stream.synchronize().unwrap();
    };
    launch([0, 1, 2, 3, 0, 1], &mut flag);
    assert_eq!(count(&stream, &flag), 0, "all in range");
    launch([0, 9, 2, -1, 0, 4], &mut flag);
    assert_eq!(count(&stream, &flag), 3, "9, -1 and 4 are out of range");
    launch([0, 9, 2, 3, 0, 1], &mut flag);
    assert_eq!(count(&stream, &flag), 4, "sticky across launches");
}

/// ROADMAP E4b: the scatter launch itself counts the updates it skips, and the word is sticky.
#[test]
fn scatter_run_checked_counts_skipped_cells() {
    let (ctx, stream) = setup();
    let upd: Vec<f32> = (0..6).map(|i| i as f32 + 1.0).collect(); // [2, 3]
    let dupd = DeviceBuffer::from_slice(&ctx, &upd).unwrap();
    let mut dout = DeviceBuffer::from_slice(&ctx, &[0.0f32; 12]).unwrap(); // [4, 3]
    let mut flag = DeviceBuffer::from_slice(&ctx, &[0u32]).unwrap();
    let desc = ScatterDescriptor {
        upd_shape: [2, 3],
        scatter_dim: 0,
        out_dim_size: 4,
        element: ElementKind::F32,
    };
    let plan =
        ScatterPlan::<f32, 2>::select(&stream, &desc, PlanPreference::default()).expect("select");
    let mut launch = |idx: [i32; 6], flag: &mut DeviceBuffer<u32>| {
        let didx = DeviceBuffer::from_slice(&ctx, &idx).unwrap();
        plan.run_checked(
            &stream,
            Workspace::None,
            ScatterArgs::<f32, 2, i32> {
                updates: TensorRef::new(dupd.as_slice(), [2, 3], contiguous_stride([2, 3]))
                    .unwrap(),
                index: TensorRef::new(didx.as_slice(), [2, 3], contiguous_stride([2, 3])).unwrap(),
                out: TensorMut::new(dout.as_slice_mut(), [4, 3], contiguous_stride([4, 3]))
                    .unwrap(),
            },
            flag,
        )
        .expect("run_checked");
        stream.synchronize().unwrap();
    };
    launch([0, 1, 2, 3, 0, 1], &mut flag);
    assert_eq!(count(&stream, &flag), 0, "all in range");
    launch([0, 9, 2, -1, 0, 4], &mut flag);
    assert_eq!(count(&stream, &flag), 3, "9, -1 and 4 are out of range");
    launch([0, 9, 2, 3, 0, 1], &mut flag);
    assert_eq!(count(&stream, &flag), 4, "sticky across launches");
}

/// ROADMAP E4b: the index_add launch itself counts the cells it skips, and the word is sticky.
#[test]
fn index_add_run_checked_counts_skipped_cells() {
    let (ctx, stream) = setup();
    let src: Vec<f32> = (0..12).map(|i| i as f32).collect(); // [4, 3]
    let dsrc = DeviceBuffer::from_slice(&ctx, &src).unwrap();
    let mut ddst = DeviceBuffer::from_slice(&ctx, &[0.0f32; 12]).unwrap();
    let mut flag = DeviceBuffer::from_slice(&ctx, &[0u32]).unwrap();
    let desc = IndexAddDescriptor {
        src_shape: [4, 3],
        add_dim: 0,
        dst_dim_size: 4,
        element: ElementKind::F32,
    };
    let plan =
        IndexAddPlan::<f32, 2>::select(&stream, &desc, PlanPreference::default()).expect("select");
    let mut launch = |idx: [i64; 4], flag: &mut DeviceBuffer<u32>| {
        let didx = DeviceBuffer::from_slice(&ctx, &idx).unwrap();
        plan.run_checked(
            &stream,
            Workspace::None,
            IndexAddArgs::<f32, 2, i64> {
                src: TensorRef::new(dsrc.as_slice(), [4, 3], contiguous_stride([4, 3])).unwrap(),
                idx: TensorRef::new(didx.as_slice(), [4], contiguous_stride([4])).unwrap(),
                dst: TensorMut::new(ddst.as_slice_mut(), [4, 3], contiguous_stride([4, 3]))
                    .unwrap(),
            },
            flag,
        )
        .expect("run_checked");
        stream.synchronize().unwrap();
    };
    launch([0, 1, 2, 3], &mut flag);
    assert_eq!(count(&stream, &flag), 0, "all in range");
    launch([1, 9, 3, -1], &mut flag);
    assert_eq!(count(&stream, &flag), 6, "two skipped rows of three cells");
    launch([0, 1, 2, 4], &mut flag);
    assert_eq!(count(&stream, &flag), 9, "sticky across launches");
}

/// ROADMAP E4b: the gather backward launch counts the cells it skips, leaves their `dsrc` cells
/// alone, and the word is sticky.
#[test]
fn gather_backward_run_checked_counts_skipped_cells() {
    let (ctx, stream) = setup();
    let dout = DeviceBuffer::from_slice(&ctx, &[1.0f32; 6]).unwrap(); // [2, 3]
    let mut dsrc = DeviceBuffer::from_slice(&ctx, &[0.0f32; 12]).unwrap(); // [4, 3]
    let mut flag = DeviceBuffer::from_slice(&ctx, &[0u32]).unwrap();
    let desc = GatherBackwardDescriptor {
        out_shape: [2, 3],
        gather_dim: 0,
        src_dim_size: 4,
        element: ElementKind::F32,
    };
    let plan = GatherBackwardPlan::<f32, 2>::select(&stream, &desc, PlanPreference::default())
        .expect("select");
    let mut launch = |idx: [i32; 6], flag: &mut DeviceBuffer<u32>| {
        let didx = DeviceBuffer::from_slice(&ctx, &idx).unwrap();
        plan.run_checked(
            &stream,
            Workspace::None,
            GatherBackwardArgs::<f32, 2, i32> {
                dout: TensorRef::new(dout.as_slice(), [2, 3], contiguous_stride([2, 3])).unwrap(),
                index: TensorRef::new(didx.as_slice(), [2, 3], contiguous_stride([2, 3])).unwrap(),
                dsrc: TensorMut::new(dsrc.as_slice_mut(), [4, 3], contiguous_stride([4, 3]))
                    .unwrap(),
            },
            flag,
        )
        .expect("run_checked");
        stream.synchronize().unwrap();
    };
    launch([0, 1, 2, 3, 0, 1], &mut flag);
    assert_eq!(count(&stream, &flag), 0, "all in range");
    launch([0, 9, 2, -1, 0, 4], &mut flag);
    assert_eq!(count(&stream, &flag), 3, "9, -1 and 4 are out of range");
    launch([0, 9, 2, 3, 0, 1], &mut flag);
    assert_eq!(count(&stream, &flag), 4, "sticky across launches");
    let mut got = vec![0.0f32; 12];
    dsrc.copy_to_host(&mut got).unwrap();
    // 6 cells per launch, 0 + 3 + 1 skipped: 18 - 4 = 14 cells accumulated one each.
    assert_eq!(got.iter().sum::<f32>(), 14.0, "skipped cells add nothing");
}

/// ROADMAP E4b: the index_select backward launch counts the cells it skips, and the word is sticky.
#[test]
fn index_select_backward_run_checked_counts_skipped_cells() {
    let (ctx, stream) = setup();
    let dout = DeviceBuffer::from_slice(&ctx, &[1.0f32; 12]).unwrap(); // [4, 3]
    let mut dsrc = DeviceBuffer::from_slice(&ctx, &[0.0f32; 12]).unwrap(); // [4, 3]
    let mut flag = DeviceBuffer::from_slice(&ctx, &[0u32]).unwrap();
    let desc = IndexSelectBackwardDescriptor {
        out_shape: [4, 3],
        select_dim: 0,
        src_dim_size: 4,
        element: ElementKind::F32,
    };
    let plan = IndexSelectBackwardPlan::<f32, 2>::select(&stream, &desc, PlanPreference::default())
        .expect("select");
    let mut launch = |idx: [i64; 4], flag: &mut DeviceBuffer<u32>| {
        let didx = DeviceBuffer::from_slice(&ctx, &idx).unwrap();
        plan.run_checked(
            &stream,
            Workspace::None,
            IndexSelectBackwardArgs::<f32, 2, i64> {
                dout: TensorRef::new(dout.as_slice(), [4, 3], contiguous_stride([4, 3])).unwrap(),
                idx: TensorRef::new(didx.as_slice(), [4], contiguous_stride([4])).unwrap(),
                dsrc: TensorMut::new(dsrc.as_slice_mut(), [4, 3], contiguous_stride([4, 3]))
                    .unwrap(),
            },
            flag,
        )
        .expect("run_checked");
        stream.synchronize().unwrap();
    };
    launch([0, 1, 2, 3], &mut flag);
    assert_eq!(count(&stream, &flag), 0, "all in range");
    launch([1, 9, 3, -1], &mut flag);
    assert_eq!(count(&stream, &flag), 6, "two skipped rows of three cells");
    launch([0, 1, 2, 4], &mut flag);
    assert_eq!(count(&stream, &flag), 9, "sticky across launches");
    let mut got = vec![0.0f32; 12];
    dsrc.copy_to_host(&mut got).unwrap();
    // 12 cells per launch, 0 + 6 + 3 skipped: 36 - 9 = 27 cells accumulated one each.
    assert_eq!(got.iter().sum::<f32>(), 27.0, "skipped cells add nothing");
}
