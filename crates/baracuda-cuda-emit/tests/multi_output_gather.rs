// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP SA-10: a gather with a second output stated on the op lowers on the strided schedule. One index is resolved
//! per iteration and every output reads that one gathered address; the out-of-range policy applies to every output alike.
//! Each case runs the kernel on the device and compares both outputs with values computed on the host.
//!
//! Run with `cargo gpu-test -p baracuda-cuda-emit --features nvrtc,device-tests --test multi_output_gather`.
#![cfg(all(feature = "nvrtc", feature = "device-tests"))]

use baracuda_cuda_emit::{Cuda, NvrtcCompiler};
use baracuda_driver::{Context, Device, DeviceBuffer, Module, Stream, init};
use unpopped::ir::{OobPolicy, OpDef, input};
use unpopped::jit::Compiler;
use unpopped::try_generate;
use unpopped_vocab::{ArchSku, ElementKind, OpCategory, OperandDesc, structure_key};

const DATA_ROWS: usize = 4;
const COLS: usize = 3;
const OUT_ROWS: usize = 6;
const SENTINEL: f32 = -777.0;

/// Gather rows of `data` by an index tensor; output 1 is stated on the op as twice the gathered value.
fn op(policy: OobPolicy) -> OpDef {
    let mut op = OpDef::gather(
        "mo_gather",
        &[ElementKind::F32],
        0,
        policy,
        ElementKind::I32,
    );
    op.extra_out_bodies = vec![(input(0) + input(0)).0];
    op
}

fn generate(policy: OobPolicy) -> unpopped::backend::GeneratedKernel {
    let data = OperandDesc::new(
        2,
        &[DATA_ROWS as i64, COLS as i64],
        &[COLS as i64, 1],
        ElementKind::F32,
        256,
    );
    let shape = [OUT_ROWS as i64, COLS as i64];
    let strides = [COLS as i64, 1];
    let idx = OperandDesc::new(2, &shape, &strides, ElementKind::I32, 256);
    let out = OperandDesc::new(2, &shape, &strides, ElementKind::F32, 256);
    let key = structure_key(
        OpCategory::BinaryElementwise,
        &[data, idx, out, out],
        ArchSku::Sm89,
    );
    try_generate(&op(policy), &key, &Cuda).expect("generate")
}

fn run(policy: OobPolicy, data: &[f32], idx: &[i32]) -> (Vec<f32>, Vec<f32>, String) {
    let kernel = generate(policy);
    init().expect("cuInit");
    let device = Device::get(0).expect("device");
    let ctx = Context::new(&device).expect("context");
    let stream = Stream::new(&ctx).expect("stream");
    let compiler = NvrtcCompiler::new(ArchSku::Sm89.into()).expect("nvrtc target");
    let ptx = compiler
        .compile(&kernel.source, &kernel.name, 5000)
        .unwrap_or_else(|e| panic!("nvrtc: {e}\n{}", kernel.source));
    let module = Module::load_ptx(&ctx, &String::from_utf8(ptx).expect("ptx utf8")).expect("load");
    let func = module.get_function(&kernel.name).expect("function");

    let cells = OUT_ROWS * COLS;
    let ddata = DeviceBuffer::from_slice(&ctx, data).expect("upload data");
    let didx = DeviceBuffer::from_slice(&ctx, idx).expect("upload index");
    let fill = vec![SENTINEL; cells];
    let dout0 = DeviceBuffer::from_slice(&ctx, &fill).expect("alloc out0");
    let dout1 = DeviceBuffer::from_slice(&ctx, &fill).expect("alloc out1");
    let (pd, pi, p0, p1) = (
        ddata.as_raw(),
        didx.as_raw(),
        dout0.as_raw(),
        dout1.as_raw(),
    );
    let (sh0, sh1) = (OUT_ROWS as i64, COLS as i64);
    let (r, one) = (COLS as i64, 1i64);
    let gext = DATA_ROWS as i64;
    let n = cells as i64;
    // SAFETY: the kernel is `(const float* in0, const int* in1, float* out0, float* out1, long long shape0, shape1, s0_0, s0_1,
    // s1_0, s1_1, so0_0, so0_1, so1_0, so1_1, gext, n)` (the emitted source is printed on a mismatch); the buffers outlive
    // the launch, which is synchronized.
    unsafe {
        func.launch()
            .grid((1, 1, 1))
            .block((64, 1, 1))
            .stream(&stream)
            .arg(&pd)
            .arg(&pi)
            .arg(&p0)
            .arg(&p1)
            .arg(&sh0)
            .arg(&sh1)
            .arg(&r)
            .arg(&one)
            .arg(&r)
            .arg(&one)
            .arg(&r)
            .arg(&one)
            .arg(&r)
            .arg(&one)
            .arg(&gext)
            .arg(&n)
            .launch()
            .unwrap_or_else(|e| panic!("launch: {e}\n{}", kernel.source));
    }
    stream.synchronize().expect("sync");
    let mut got0 = vec![0f32; cells];
    let mut got1 = vec![0f32; cells];
    dout0.copy_to_host(&mut got0).expect("download out0");
    dout1.copy_to_host(&mut got1).expect("download out1");
    (got0, got1, kernel.source)
}

fn data() -> Vec<f32> {
    (0..DATA_ROWS * COLS)
        .map(|i| i as f32 * 3.0 + 0.5)
        .collect()
}

/// Rows 0..3 are in range; -1 and 4 are out of range.
fn index() -> Vec<i32> {
    vec![2, 0, 3, -1, 1, 4, 3, 3, 0, 1, 2, 0, 1, 1, 1, 0, 2, 3]
}

fn check(policy: OobPolicy, oob_value: impl Fn(i32, usize) -> Option<f32>) {
    let (d, idx) = (data(), index());
    let (a, b, src) = run(policy, &d, &idx);
    for r in 0..OUT_ROWS {
        for c in 0..COLS {
            let i = idx[r * COLS + c];
            let want = if (0..DATA_ROWS as i32).contains(&i) {
                Some(d[i as usize * COLS + c])
            } else {
                oob_value(i, c)
            };
            let cell = r * COLS + c;
            match want {
                Some(v) => {
                    assert_eq!(a[cell], v, "out0 ({r}, {c}) {policy:?}\n{src}");
                    assert_eq!(b[cell], v + v, "out1 ({r}, {c}) {policy:?}\n{src}");
                }
                None => {
                    assert_eq!(a[cell], SENTINEL, "out0 ({r}, {c}) untouched\n{src}");
                    assert_eq!(b[cell], SENTINEL, "out1 ({r}, {c}) untouched\n{src}");
                }
            }
        }
    }
}

#[test]
fn skip_leaves_both_outputs_untouched_where_the_index_is_out_of_range() {
    check(OobPolicy::Skip, |_, _| None);
}

#[test]
fn zero_fill_stores_zero_in_both_outputs_where_the_index_is_out_of_range() {
    check(OobPolicy::ZeroFill, |_, _| Some(0.0));
}

#[test]
fn clamp_reads_the_nearest_row_for_both_outputs() {
    let d = data();
    check(OobPolicy::Clamp, move |i, c| {
        let row = if i < 0 { 0 } else { DATA_ROWS - 1 };
        Some(d[row * COLS + c])
    });
}
