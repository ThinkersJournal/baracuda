// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP SA-10: a multi-output elementwise op whose input is read through a view lowers on the strided schedule, and every
//! output holds what the view names. Each case runs the generated kernel on the device and compares both outputs with values
//! computed on the host from the view's own definition.
//!
//! Run with `cargo gpu-test -p baracuda-cuda-emit --features nvrtc,device-tests --test multi_output_view`.
#![cfg(all(feature = "nvrtc", feature = "device-tests"))]

use baracuda_cuda_emit::{Cuda, NvrtcCompiler};
use baracuda_driver::{Context, Device, DeviceBuffer, Module, Stream, init};
use unpopped::ir::{OpDef, View, input, konst};
use unpopped::jit::Compiler;
use unpopped::try_generate;
use unpopped_vocab::{ArchSku, ElementKind, OpCategory, OperandDesc, structure_key};

const ROWS: usize = 4;
const COLS: usize = 3;

/// `out0 = in0 + 1`, `out1 = in0 * 2`, with `in0` read through `view`.
fn op(view: View) -> OpDef {
    OpDef::elementwise_multi(
        "mo_view",
        1,
        &[ElementKind::F32],
        vec![input(0) + konst(1.0), input(0) * konst(2.0)],
    )
    .with_views(vec![view])
}

/// The input operand's own strides (`s0`), the iteration space being `ROWS x COLS`.
fn generate(view: View, s0: [i64; 2]) -> unpopped::backend::GeneratedKernel {
    let shape = [ROWS as i64, COLS as i64];
    let src = OperandDesc::new(2, &shape, &s0, ElementKind::F32, 256);
    let out = OperandDesc::new(2, &shape, &[COLS as i64, 1], ElementKind::F32, 256);
    let key = structure_key(
        OpCategory::BinaryElementwise,
        &[src, out, out],
        ArchSku::Sm89,
    );
    try_generate(&op(view), &key, &Cuda).expect("generate")
}

/// Run the kernel over `data` (the backing buffer the view indexes); return both `ROWS x COLS` outputs.
fn run(
    kernel: &unpopped::backend::GeneratedKernel,
    data: &[f32],
    s0: [i64; 2],
) -> (Vec<f32>, Vec<f32>) {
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

    let din = DeviceBuffer::from_slice(&ctx, data).expect("upload");
    let dout0 = DeviceBuffer::<f32>::zeros(&ctx, ROWS * COLS).expect("alloc out0");
    let dout1 = DeviceBuffer::<f32>::zeros(&ctx, ROWS * COLS).expect("alloc out1");
    let (pin, pout0, pout1) = (din.as_raw(), dout0.as_raw(), dout1.as_raw());
    let n = (ROWS * COLS) as i64;
    let (sh0, sh1) = (ROWS as i64, COLS as i64);
    let (so0, so1) = (COLS as i64, 1i64);
    // SAFETY: the kernel is `(const float* in0, float* out0, float* out1, long long shape0, shape1, s0_0, s0_1, so0_0, so0_1,
    // so1_0, so1_1, n)` (the emitted source is printed on a mismatch); the buffers outlive the launch, which is synchronized.
    unsafe {
        func.launch()
            .grid((1, 1, 1))
            .block((64, 1, 1))
            .stream(&stream)
            .arg(&pin)
            .arg(&pout0)
            .arg(&pout1)
            .arg(&sh0)
            .arg(&sh1)
            .arg(&s0[0])
            .arg(&s0[1])
            .arg(&so0)
            .arg(&so1)
            .arg(&so0)
            .arg(&so1)
            .arg(&n)
            .launch()
            .unwrap_or_else(|e| panic!("launch: {e}\n{}", kernel.source));
    }
    stream.synchronize().expect("sync");
    let mut got0 = vec![0f32; ROWS * COLS];
    let mut got1 = vec![0f32; ROWS * COLS];
    dout0.copy_to_host(&mut got0).expect("download out0");
    dout1.copy_to_host(&mut got1).expect("download out1");
    (got0, got1)
}

/// Distinct values, so a wrong address cannot read the right number.
fn backing(len: usize) -> Vec<f32> {
    (0..len).map(|i| i as f32 * 3.0 + 0.5).collect()
}

#[test]
fn a_transposed_read_feeds_both_outputs() {
    // The producer is stored `COLS x ROWS` row-major: strides (ROWS, 1). Iteration (r, c) reads producer (c, r).
    let s0 = [ROWS as i64, 1];
    let data = backing(ROWS * COLS);
    let kernel = generate(View::Permute { perm: vec![1, 0] }, s0);
    let (a, b) = run(&kernel, &data, s0);
    for r in 0..ROWS {
        for c in 0..COLS {
            let x = data[c * ROWS + r];
            assert_eq!(
                a[r * COLS + c],
                x + 1.0,
                "out0 ({r}, {c})\n{}",
                kernel.source
            );
            assert_eq!(
                b[r * COLS + c],
                x * 2.0,
                "out1 ({r}, {c})\n{}",
                kernel.source
            );
        }
    }
}

#[test]
fn a_layout_view_feeds_both_outputs() {
    // Iteration [4, 3]; row stride 7, column stride 2: element (r, c) is at 7r + 2c.
    let (rs, cs) = (7i64, 2i64);
    let view = View::Layout {
        shape: vec![ROWS as i64, COLS as i64],
        stride: vec![rs, cs],
    };
    let s0 = [COLS as i64, 1];
    let data = backing(30);
    let kernel = generate(view, s0);
    let (a, b) = run(&kernel, &data, s0);
    for r in 0..ROWS {
        for c in 0..COLS {
            let x = data[(r as i64 * rs + c as i64 * cs) as usize];
            assert_eq!(
                a[r * COLS + c],
                x + 1.0,
                "out0 ({r}, {c})\n{}",
                kernel.source
            );
            assert_eq!(
                b[r * COLS + c],
                x * 2.0,
                "out1 ({r}, {c})\n{}",
                kernel.source
            );
        }
    }
}
