// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP SA-10: a scatter with a second output stated on the op lowers on the strided schedule. One destination index is
//! resolved per iteration and every output is combined into its own destination at that one address; an out-of-range index
//! skips the store in every output. Each case runs the kernel on the device and compares both outputs with host values.
//!
//! Run with `cargo gpu-test -p baracuda-cuda-emit --features nvrtc,device-tests --test multi_output_scatter`.
#![cfg(all(feature = "nvrtc", feature = "device-tests"))]

use baracuda_cuda_emit::{Cuda, NvrtcCompiler};
use baracuda_driver::{Context, Device, DeviceBuffer, Module, Stream, init};
use unpopped::ir::{OpDef, input};
use unpopped::jit::Compiler;
use unpopped::try_generate;
use unpopped_vocab::{ArchSku, ElementKind, OpCategory, OperandDesc, structure_key};

const SRC_ROWS: usize = 6;
const DST_ROWS: usize = 4;
const COLS: usize = 2;

/// Output 1 is stated on the op as twice the stored value.
fn with_double(mut op: OpDef) -> OpDef {
    op.extra_out_bodies = vec![(input(0) + input(0)).0];
    op
}

fn generate(op: &OpDef, dtype: ElementKind) -> unpopped::backend::GeneratedKernel {
    let src_shape = [SRC_ROWS as i64, COLS as i64];
    let dst_shape = [DST_ROWS as i64, COLS as i64];
    let strides = [COLS as i64, 1];
    let src = OperandDesc::new(2, &src_shape, &strides, dtype, 256);
    let idx = OperandDesc::new(2, &src_shape, &strides, ElementKind::I32, 256);
    let dst = OperandDesc::new(2, &dst_shape, &strides, dtype, 256);
    let key = structure_key(
        OpCategory::BinaryElementwise,
        &[src, idx, dst, dst],
        ArchSku::Sm89,
    );
    try_generate(op, &key, &Cuda).expect("generate")
}

macro_rules! launcher {
    ($name:ident, $t:ty) => {
        /// Launch the scatter over `src` / `idx` into two destinations pre-filled with `fill`; return both.
        fn $name(
            kernel: &unpopped::backend::GeneratedKernel,
            src: &[$t],
            idx: &[i32],
            fill: $t,
        ) -> (Vec<$t>, Vec<$t>) {
            init().expect("cuInit");
            let device = Device::get(0).expect("device");
            let ctx = Context::new(&device).expect("context");
            let stream = Stream::new(&ctx).expect("stream");
            let compiler = NvrtcCompiler::new(ArchSku::Sm89.into()).expect("nvrtc target");
            let ptx = compiler
                .compile(&kernel.source, &kernel.name, 5000)
                .unwrap_or_else(|e| panic!("nvrtc: {e}\n{}", kernel.source));
            let module =
                Module::load_ptx(&ctx, &String::from_utf8(ptx).expect("ptx utf8")).expect("load");
            let func = module.get_function(&kernel.name).expect("function");

            let dst_cells = DST_ROWS * COLS;
            let dsrc = DeviceBuffer::from_slice(&ctx, src).expect("upload src");
            let didx = DeviceBuffer::from_slice(&ctx, idx).expect("upload idx");
            let fills = vec![fill; dst_cells];
            let dout0 = DeviceBuffer::from_slice(&ctx, &fills).expect("alloc out0");
            let dout1 = DeviceBuffer::from_slice(&ctx, &fills).expect("alloc out1");
            let (ps, pi, p0, p1) = (dsrc.as_raw(), didx.as_raw(), dout0.as_raw(), dout1.as_raw());
            let (sh0, sh1) = (SRC_ROWS as i64, COLS as i64);
            let (r, one) = (COLS as i64, 1i64);
            let sext = DST_ROWS as i64;
            let n = (SRC_ROWS * COLS) as i64;
            // SAFETY: the kernel is `(const T* in0, const int* in1, T* out0, T* out1, long long shape0, shape1, s0_0, s0_1, s1_0, s1_1,
            // so0_0, so0_1, so1_0, so1_1, sext, n)` (the emitted source is printed on a mismatch); the buffers outlive the launch,
            // which is synchronized.
            unsafe {
                func.launch()
                    .grid((1, 1, 1))
                    .block((64, 1, 1))
                    .stream(&stream)
                    .arg(&ps)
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
                    .arg(&sext)
                    .arg(&n)
                    .launch()
                    .unwrap_or_else(|e| panic!("launch: {e}\n{}", kernel.source));
            }
            stream.synchronize().expect("sync");
            let mut got0 = vec![<$t>::default(); dst_cells];
            let mut got1 = vec![<$t>::default(); dst_cells];
            dout0.copy_to_host(&mut got0).expect("download out0");
            dout1.copy_to_host(&mut got1).expect("download out1");
            (got0, got1)
        }
    };
}

launcher!(run_i32, i32);
launcher!(run_f32, f32);

#[test]
fn scatter_add_stores_both_outputs_at_one_address_and_skips_out_of_range() {
    let op = with_double(OpDef::scatter_add(
        "mo_scatter_add",
        &[ElementKind::I32],
        0,
        ElementKind::I32,
    ));
    let kernel = generate(&op, ElementKind::I32);
    let src: Vec<i32> = (1..=12).collect();
    // Duplicate targets (0 twice, 3 three times); 9 and -2 are out of range and skipped.
    let idx: Vec<i32> = vec![0, 0, 3, 3, 9, 9, 3, 3, 0, 0, -2, -2];
    let (a, b) = run_i32(&kernel, &src, &idx, 0);
    let mut want = vec![0i32; DST_ROWS * COLS];
    for k in 0..SRC_ROWS * COLS {
        let row = idx[k];
        if (0..DST_ROWS as i32).contains(&row) {
            want[row as usize * COLS + k % COLS] += src[k];
        }
    }
    assert_eq!(
        want.iter().sum::<i32>(),
        1 + 2 + 3 + 4 + 7 + 8 + 9 + 10,
        "the skipped rows add nothing"
    );
    assert_eq!(a, want, "out0\n{}", kernel.source);
    let doubled: Vec<i32> = want.iter().map(|x| x * 2).collect();
    assert_eq!(b, doubled, "out1\n{}", kernel.source);
}

#[test]
fn an_assigning_scatter_stores_both_outputs_and_leaves_skipped_cells() {
    let op = with_double(OpDef::scatter(
        "mo_scatter",
        &[ElementKind::F32],
        0,
        ElementKind::I32,
    ));
    let kernel = generate(&op, ElementKind::F32);
    let src: Vec<f32> = vec![
        10.0, 11.0, 20.0, 21.0, 30.0, 31.0, 40.0, 41.0, 50.0, 51.0, 60.0, 61.0,
    ];
    // Unique targets 3, 0, 1 (Assign with duplicates has no defined order); 7, -1 and 9 are out of range.
    let idx: Vec<i32> = vec![3, 3, 0, 0, 7, 7, 1, 1, -1, -1, 9, 9];
    let sentinel = -5.0f32;
    let (a, b) = run_f32(&kernel, &src, &idx, sentinel);
    let mut want = vec![sentinel; DST_ROWS * COLS];
    for k in 0..SRC_ROWS * COLS {
        let row = idx[k];
        if (0..DST_ROWS as i32).contains(&row) {
            want[row as usize * COLS + k % COLS] = src[k];
        }
    }
    let want1: Vec<f32> = want
        .iter()
        .map(|&x| if x == sentinel { sentinel } else { x * 2.0 })
        .collect();
    assert_eq!(a, want, "out0\n{}", kernel.source);
    assert_eq!(b, want1, "out1\n{}", kernel.source);
    assert!(want.contains(&sentinel), "some cell is never written");
}
