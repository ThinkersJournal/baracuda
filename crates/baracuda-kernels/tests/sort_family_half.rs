// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP E2: `f16` / `bf16` for the sort family. The order is the one `f32`
//! uses, applied to the exact `f32` widening of each half value: NaN (every
//! payload, either sign) is the largest value, `-0 == +0`, equal values come out
//! in ascending index order, subnormals are not flushed. Outputs are compared as
//! BITS, so a canonicalised payload or a lost sign of zero fails.
#![cfg(feature = "device-tests")]

use baracuda_driver::{Context, Device, DeviceBuffer, Stream, init};
use baracuda_kernels::{
    ArgsortArgs, ArgsortDescriptor, ArgsortPlan, Element, KernelDtype, KthvalueArgs,
    KthvalueBackwardArgs, KthvalueBackwardDescriptor, KthvalueBackwardPlan, KthvalueDescriptor,
    KthvaluePlan, MsortArgs, MsortBackwardArgs, MsortBackwardDescriptor, MsortBackwardPlan,
    MsortDescriptor, MsortPlan, PlanPreference, SearchsortedArgs, SearchsortedDescriptor,
    SearchsortedPlan, SortArgs, SortBackwardArgs, SortBackwardDescriptor, SortBackwardPlan,
    SortDescriptor, SortPlan, TensorMut, TensorRef, TopkArgs, TopkBackwardArgs,
    TopkBackwardDescriptor, TopkBackwardPlan, TopkDescriptor, TopkPlan, UniqueArgs,
    UniqueConsecutiveArgs, UniqueConsecutiveDescriptor, UniqueConsecutivePlan, UniqueDescriptor,
    UniquePlan, Workspace, contiguous_stride,
};
use baracuda_types::DeviceRepr;
use half::{bf16, f16};

trait Half: Element + DeviceRepr + Copy + std::fmt::Debug {
    /// Special values as raw bits, plus ordinary values with repeats.
    const POOL: &'static [u16];
    fn bits(self) -> u16;
    fn of_bits(b: u16) -> Self;
    fn wide(self) -> f32;
}

impl Half for f16 {
    const POOL: &'static [u16] = &[
        0xfc00, 0x7c00, // -inf, +inf
        0xfbff, 0x7bff, // -65504, 65504
        0x8000, 0x0000, // -0, +0
        0x8001, 0x0001, 0x83ff, 0x03ff, // subnormals
        0x7e00, 0x7c01, 0xfe00, 0xffff, // NaN payloads, both signs
        0x3c00, 0xbc00, 0x4100, 0xc100, 0x3c00, 0x4100,
    ];
    fn bits(self) -> u16 {
        self.to_bits()
    }
    fn of_bits(b: u16) -> Self {
        f16::from_bits(b)
    }
    fn wide(self) -> f32 {
        self.to_f32()
    }
}

impl Half for bf16 {
    const POOL: &'static [u16] = &[
        0xff80, 0x7f80, // -inf, +inf
        0xff7f, 0x7f7f, // largest finite
        0x8000, 0x0000, // -0, +0
        0x8001, 0x0001, 0x807f, 0x007f, // subnormals
        0x7fc0, 0x7f81, 0xffc0, 0xffff, // NaN payloads, both signs
        0x3f80, 0xbf80, 0x4020, 0xc020, 0x3f80, 0x4020,
    ];
    fn bits(self) -> u16 {
        self.to_bits()
    }
    fn of_bits(b: u16) -> Self {
        bf16::from_bits(b)
    }
    fn wide(self) -> f32 {
        self.to_f32()
    }
}

fn setup() -> (Context, Stream) {
    init().expect("driver init");
    let device = Device::get(0).expect("device 0");
    let ctx = Context::new(&device).expect("context");
    let stream = Stream::new(&ctx).expect("stream");
    (ctx, stream)
}

/// `batch` rows of `n` values drawn from the pool (deterministic).
fn rows<T: Half>(batch: usize, n: usize) -> Vec<T> {
    let mut s = 0x5eed_u64 ^ n as u64;
    (0..batch * n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            T::of_bits(T::POOL[(s >> 33) as usize % T::POOL.len()])
        })
        .collect()
}

/// NaN is the largest value; equal values (and NaN against NaN) are `Equal`.
fn cmp(a: f32, b: f32) -> std::cmp::Ordering {
    a.partial_cmp(&b)
        .unwrap_or_else(|| a.is_nan().cmp(&b.is_nan()))
}

/// The reference permutation of one row: stable, so ties keep ascending index.
fn order<T: Half>(row: &[T], descending: bool) -> Vec<i32> {
    let mut idx: Vec<i32> = (0..row.len() as i32).collect();
    idx.sort_by(|&a, &b| {
        let o = cmp(row[a as usize].wide(), row[b as usize].wide());
        if descending { o.reverse() } else { o }
    });
    idx
}

fn bits<T: Half>(v: &[T]) -> Vec<u16> {
    v.iter().map(|x| x.bits()).collect()
}

fn up<T: DeviceRepr + Copy>(ctx: &Context, v: &[T]) -> DeviceBuffer<T> {
    DeviceBuffer::from_slice(ctx, v).expect("upload")
}

fn down<T: DeviceRepr + Copy>(stream: &Stream, buf: &DeviceBuffer<T>, fill: T) -> Vec<T> {
    stream.synchronize().expect("sync");
    let mut v = vec![fill; buf.len()];
    buf.copy_to_host(&mut v).expect("download");
    v
}

macro_rules! r {
    ($b:expr, $s:expr) => {
        TensorRef::new($b.as_slice(), $s, contiguous_stride($s)).unwrap()
    };
}
macro_rules! w {
    ($b:expr, $s:expr) => {
        TensorMut::new($b.as_slice_mut(), $s, contiguous_stride($s)).unwrap()
    };
}

fn check_sorts<T: Half>(ctx: &Context, stream: &Stream, batch: usize, n: usize) {
    let data = rows::<T>(batch, n);
    let shape = [batch as i32, n as i32];
    let zero = T::of_bits(0);
    let input = up(ctx, &data);
    let element = <T as KernelDtype>::KIND;
    for descending in [false, true] {
        let want_idx: Vec<i32> = data
            .chunks(n)
            .flat_map(|row| order(row, descending))
            .collect();
        let want_vals: Vec<u16> = want_idx
            .iter()
            .enumerate()
            .map(|(i, &j)| data[i / n * n + j as usize].bits())
            .collect();
        let tag = format!("{element:?} n {n} descending {descending}");

        let mut vals = up(ctx, &vec![zero; batch * n]);
        let mut idx = up(ctx, &vec![-1i32; batch * n]);
        let desc = SortDescriptor {
            batch: shape[0],
            row_len: shape[1],
            descending,
            element,
        };
        SortPlan::<T>::select(stream, &desc, PlanPreference::default())
            .expect("select sort")
            .run(
                stream,
                Workspace::None,
                SortArgs {
                    input: r!(input, shape),
                    values: w!(vals, shape),
                    indices: w!(idx, shape),
                },
            )
            .expect("sort");
        assert_eq!(down(stream, &idx, 0), want_idx, "sort indices {tag}");
        assert_eq!(bits(&down(stream, &vals, zero)), want_vals, "sort {tag}");

        let mut mvals = up(ctx, &vec![zero; batch * n]);
        let mut midx = up(ctx, &vec![-1i32; batch * n]);
        let desc = MsortDescriptor {
            batch: shape[0],
            row_len: shape[1],
            descending,
            element,
        };
        MsortPlan::<T>::select(stream, &desc, PlanPreference::default())
            .expect("select msort")
            .run(
                stream,
                Workspace::None,
                MsortArgs {
                    input: r!(input, shape),
                    values: w!(mvals, shape),
                    indices: w!(midx, shape),
                },
            )
            .expect("msort");
        assert_eq!(down(stream, &midx, 0), want_idx, "msort indices {tag}");
        assert_eq!(bits(&down(stream, &mvals, zero)), want_vals, "msort {tag}");

        let mut aidx = up(ctx, &vec![-1i32; batch * n]);
        let desc = ArgsortDescriptor {
            batch: shape[0],
            row_len: shape[1],
            descending,
            element,
        };
        ArgsortPlan::<T>::select(stream, &desc, PlanPreference::default())
            .expect("select argsort")
            .run(
                stream,
                Workspace::None,
                ArgsortArgs {
                    input: r!(input, shape),
                    indices: w!(aidx, shape),
                },
            )
            .expect("argsort");
        assert_eq!(down(stream, &aidx, 0), want_idx, "argsort {tag}");

        // Backward: dx[idx[i]] = dy[i]. `dy` is the sorted values, so dx must
        // be the input again, bit for bit.
        let dy = up(
            ctx,
            &want_vals.iter().map(|&b| T::of_bits(b)).collect::<Vec<_>>(),
        );
        let mut dx = up(ctx, &vec![zero; batch * n]);
        let desc = SortBackwardDescriptor {
            batch: shape[0],
            row_len: shape[1],
            element,
        };
        SortBackwardPlan::<T>::select(stream, &desc, PlanPreference::default())
            .expect("select sort backward")
            .run(
                stream,
                Workspace::None,
                SortBackwardArgs {
                    dy: r!(dy, shape),
                    indices: r!(idx, shape),
                    dx: w!(dx, shape),
                },
            )
            .expect("sort backward");
        assert_eq!(bits(&down(stream, &dx, zero)), bits(&data), "sort bw {tag}");

        let mut mdx = up(ctx, &vec![zero; batch * n]);
        let desc = MsortBackwardDescriptor {
            batch: shape[0],
            row_len: shape[1],
            element,
        };
        MsortBackwardPlan::<T>::select(stream, &desc, PlanPreference::default())
            .expect("select msort backward")
            .run(
                stream,
                Workspace::None,
                MsortBackwardArgs {
                    dy: r!(dy, shape),
                    indices: r!(midx, shape),
                    dx: w!(mdx, shape),
                },
            )
            .expect("msort backward");
        assert_eq!(
            bits(&down(stream, &mdx, zero)),
            bits(&data),
            "msort bw {tag}"
        );
    }
}

fn check_topk_and_kthvalue<T: Half>(ctx: &Context, stream: &Stream, batch: usize, n: usize) {
    let data = rows::<T>(batch, n);
    let shape = [batch as i32, n as i32];
    let zero = T::of_bits(0);
    let input = up(ctx, &data);
    let element = <T as KernelDtype>::KIND;
    let k = n.min(17);
    let kshape = [batch as i32, k as i32];
    for largest in [true, false] {
        let want_idx: Vec<i32> = data
            .chunks(n)
            .flat_map(|row| order(row, largest).into_iter().take(k))
            .collect();
        let want_vals: Vec<u16> = want_idx
            .iter()
            .enumerate()
            .map(|(i, &j)| data[i / k * n + j as usize].bits())
            .collect();
        let tag = format!("{element:?} n {n} k {k} largest {largest}");
        let mut vals = up(ctx, &vec![zero; batch * k]);
        let mut idx = up(ctx, &vec![-1i32; batch * k]);
        let desc = TopkDescriptor {
            batch: shape[0],
            row_len: shape[1],
            k: k as i32,
            largest,
            element,
        };
        TopkPlan::<T>::select(stream, &desc, PlanPreference::default())
            .expect("select topk")
            .run(
                stream,
                Workspace::None,
                TopkArgs {
                    input: r!(input, shape),
                    values: w!(vals, kshape),
                    indices: w!(idx, kshape),
                },
            )
            .expect("topk");
        assert_eq!(down(stream, &idx, 0), want_idx, "topk indices {tag}");
        assert_eq!(bits(&down(stream, &vals, zero)), want_vals, "topk {tag}");

        let dy = up(
            ctx,
            &want_vals.iter().map(|&b| T::of_bits(b)).collect::<Vec<_>>(),
        );
        let mut dx = up(ctx, &vec![T::of_bits(0x3c00); batch * n]);
        let desc = TopkBackwardDescriptor {
            batch: shape[0],
            row_len: shape[1],
            k: k as i32,
            element,
        };
        TopkBackwardPlan::<T>::select(stream, &desc, PlanPreference::default())
            .expect("select topk backward")
            .run(
                stream,
                Workspace::None,
                TopkBackwardArgs {
                    dy: r!(dy, kshape),
                    indices: r!(idx, kshape),
                    dx: w!(dx, shape),
                },
            )
            .expect("topk backward");
        let mut want_dx = vec![0u16; batch * n];
        for (i, (&j, &v)) in want_idx.iter().zip(&want_vals).enumerate() {
            want_dx[i / k * n + j as usize] = v;
        }
        assert_eq!(bits(&down(stream, &dx, zero)), want_dx, "topk bw {tag}");
    }

    // kthvalue: the k-th smallest (0-based).
    let kth = k - 1;
    let bshape = [batch as i32];
    let want_idx: Vec<i32> = data.chunks(n).map(|row| order(row, false)[kth]).collect();
    let want_vals: Vec<u16> = want_idx
        .iter()
        .enumerate()
        .map(|(i, &j)| data[i * n + j as usize].bits())
        .collect();
    let mut vals = up(ctx, &vec![zero; batch]);
    let mut idx = up(ctx, &vec![-1i32; batch]);
    let desc = KthvalueDescriptor {
        batch: shape[0],
        row_len: shape[1],
        k: kth as i32,
        element,
    };
    KthvaluePlan::<T>::select(stream, &desc, PlanPreference::default())
        .expect("select kthvalue")
        .run(
            stream,
            Workspace::None,
            KthvalueArgs {
                input: r!(input, shape),
                values: w!(vals, bshape),
                indices: w!(idx, bshape),
            },
        )
        .expect("kthvalue");
    assert_eq!(
        down(stream, &idx, 0),
        want_idx,
        "kthvalue indices {element:?}"
    );
    assert_eq!(
        bits(&down(stream, &vals, zero)),
        want_vals,
        "kthvalue {element:?}"
    );

    let dy = up(
        ctx,
        &want_vals.iter().map(|&b| T::of_bits(b)).collect::<Vec<_>>(),
    );
    let mut dx = up(ctx, &vec![T::of_bits(0x3c00); batch * n]);
    let desc = KthvalueBackwardDescriptor {
        batch: shape[0],
        row_len: shape[1],
        element,
    };
    KthvalueBackwardPlan::<T>::select(stream, &desc, PlanPreference::default())
        .expect("select kthvalue backward")
        .run(
            stream,
            Workspace::None,
            KthvalueBackwardArgs {
                dy: r!(dy, bshape),
                indices: r!(idx, bshape),
                dx: w!(dx, shape),
            },
        )
        .expect("kthvalue backward");
    let mut want_dx = vec![0u16; batch * n];
    for (i, (&j, &v)) in want_idx.iter().zip(&want_vals).enumerate() {
        want_dx[i * n + j as usize] = v;
    }
    assert_eq!(
        bits(&down(stream, &dx, zero)),
        want_dx,
        "kthvalue bw {element:?}"
    );
}

fn check_searchsorted<T: Half>(ctx: &Context, stream: &Stream) {
    let pool: Vec<T> = T::POOL.iter().map(|&b| T::of_bits(b)).collect();
    let sorted: Vec<T> = order(&pool, false)
        .into_iter()
        .map(|i| pool[i as usize])
        .collect();
    let n = pool.len() as i32;
    let seq = up(ctx, &sorted);
    let queries = up(ctx, &pool);
    for right in [false, true] {
        let want: Vec<i32> = pool
            .iter()
            .map(|q| {
                sorted
                    .iter()
                    .filter(|s| {
                        let o = cmp(s.wide(), q.wide());
                        o.is_lt() || (right && o.is_eq())
                    })
                    .count() as i32
            })
            .collect();
        let mut out = up(ctx, &vec![-1i32; pool.len()]);
        let desc = SearchsortedDescriptor {
            num_queries: i64::from(n),
            len_sorted: n,
            right,
            element: <T as KernelDtype>::KIND,
        };
        SearchsortedPlan::<T>::select(stream, &desc, PlanPreference::default())
            .expect("select searchsorted")
            .run(
                stream,
                Workspace::None,
                SearchsortedArgs {
                    sorted_seq: r!(seq, [n]),
                    values: r!(queries, [n]),
                    output: w!(out, [n]),
                },
            )
            .expect("searchsorted");
        assert_eq!(down(stream, &out, 0), want, "searchsorted right {right}");
    }
}

/// Runs of equal values (a NaN equals nothing, `-0 == +0`): the first element's
/// bits and the run length.
fn runs<T: Half>(row: &[T]) -> (Vec<u16>, Vec<i32>) {
    let (mut v, mut c) = (Vec::new(), Vec::new());
    for (i, x) in row.iter().enumerate() {
        if i == 0 || x.wide() != row[i - 1].wide() {
            v.push(x.bits());
            c.push(1);
        } else {
            *c.last_mut().unwrap() += 1;
        }
    }
    (v, c)
}

fn check_unique<T: Half>(ctx: &Context, stream: &Stream, n: usize) {
    let data = rows::<T>(1, n);
    let shape = [1, n as i32];
    let zero = T::of_bits(0);
    let input = up(ctx, &data);
    let element = <T as KernelDtype>::KIND;
    let check = |values: Vec<T>, counts: Vec<i32>, counter: Vec<i32>, row: &[T], what: &str| {
        let (v, c) = runs(row);
        assert_eq!(counter[0] as usize, v.len(), "{what} count {element:?}");
        assert_eq!(bits(&values[..v.len()]), v, "{what} values {element:?}");
        assert_eq!(counts[..c.len()], c[..], "{what} counts {element:?}");
    };

    let mut values = up(ctx, &vec![zero; n]);
    let mut counts = up(ctx, &vec![0i32; n]);
    let mut counter = up(ctx, &[0i32]);
    let desc = UniqueConsecutiveDescriptor {
        batch: 1,
        row_len: n as i32,
        max_unique: n as i32,
        return_counts: true,
        element,
    };
    UniqueConsecutivePlan::<T>::select(stream, &desc, PlanPreference::default())
        .expect("select unique_consecutive")
        .run(
            stream,
            Workspace::None,
            UniqueConsecutiveArgs {
                input: r!(input, shape),
                values: w!(values, shape),
                counts: w!(counts, shape),
                counter: w!(counter, [1]),
            },
        )
        .expect("unique_consecutive");
    check(
        down(stream, &values, zero),
        down(stream, &counts, 0),
        down(stream, &counter, 0),
        &data,
        "unique_consecutive",
    );

    let mut sorted = up(ctx, &vec![zero; n]);
    let mut sorted_idx = up(ctx, &vec![0i32; n]);
    let desc = UniqueDescriptor {
        batch: 1,
        row_len: n as i32,
        max_unique: n as i32,
        element,
    };
    UniquePlan::<T>::select(stream, &desc, PlanPreference::default())
        .expect("select unique")
        .run(
            stream,
            Workspace::None,
            UniqueArgs {
                input: r!(input, shape),
                sorted_scratch: w!(sorted, shape),
                sorted_idx_scratch: w!(sorted_idx, shape),
                values: w!(values, shape),
                counts: w!(counts, shape),
                counter: w!(counter, [1]),
            },
        )
        .expect("unique");
    let want_row: Vec<T> = order(&data, false)
        .into_iter()
        .map(|i| data[i as usize])
        .collect();
    check(
        down(stream, &values, zero),
        down(stream, &counts, 0),
        down(stream, &counter, 0),
        &want_row,
        "unique",
    );
}

fn all<T: Half>() {
    let (ctx, stream) = setup();
    for n in [8, 33, 257, 1024] {
        check_sorts::<T>(&ctx, &stream, 5, n);
        check_topk_and_kthvalue::<T>(&ctx, &stream, 5, n);
        check_unique::<T>(&ctx, &stream, n);
    }
    check_searchsorted::<T>(&ctx, &stream);
    // No half radix kernel: a long row is declined at select.
    let desc = ArgsortDescriptor {
        batch: 1,
        row_len: 1025,
        descending: false,
        element: <T as KernelDtype>::KIND,
    };
    assert!(ArgsortPlan::<T>::select(&stream, &desc, PlanPreference::default()).is_err());
}

#[test]
fn sort_family_f16() {
    all::<f16>();
}

#[test]
fn sort_family_bf16() {
    all::<bf16>();
}
