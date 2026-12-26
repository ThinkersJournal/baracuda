// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP SA-10: a multi-output elementwise op with a runtime base offset on its input and its outputs lowers on the
//! strided schedule. The kernel runs on the device over buffers padded with a sentinel; every output must hold the values
//! computed on the host at the offset, and the padding before and after each output must be untouched.
//!
//! Run with `cargo gpu-test -p baracuda-cuda-emit --features nvrtc,device-tests --test multi_output_offset`.
#![cfg(all(feature = "nvrtc", feature = "device-tests"))]

use baracuda_cuda_emit::{Cuda, NvrtcCompiler};
use baracuda_driver::{Context, Device, DeviceBuffer, Module, Stream, init};
use unpopped::ir::{BaseOffset, OpDef, input, konst};
use unpopped::jit::Compiler;
use unpopped::try_generate;
use unpopped_vocab::{ArchSku, ElementKind, OpCategory, OperandDesc, structure_key};

const ROWS: usize = 4;
const COLS: usize = 3;
const IN_OFF: usize = 5;
const OUT_OFF: usize = 7;
const PAD: usize = 4;
const SENTINEL: f32 = -12345.0;

/// `out0 = in0 + 1`, `out1 = in0 * 2`; the input and every output carry a runtime offset.
fn kernel() -> unpopped::backend::GeneratedKernel {
    let op = OpDef::elementwise_multi(
        "mo_offset",
        1,
        &[ElementKind::F32],
        vec![input(0) + konst(1.0), input(0) * konst(2.0)],
    )
    .with_base_offsets(vec![BaseOffset::Runtime], BaseOffset::Runtime);
    let shape = [ROWS as i64, COLS as i64];
    let strides = [COLS as i64, 1];
    let d = OperandDesc::new(2, &shape, &strides, ElementKind::F32, 256);
    let key = structure_key(OpCategory::BinaryElementwise, &[d, d, d], ArchSku::Sm89);
    try_generate(&op, &key, &Cuda).expect("generate")
}

#[test]
fn a_runtime_offset_shifts_the_input_and_every_output() {
    let kernel = kernel();
    assert!(
        kernel.name.ends_with("_off0o"),
        "entry point name: {}",
        kernel.name
    );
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

    let cells = ROWS * COLS;
    // Distinct values after IN_OFF sentinel elements; a wrong base reads a sentinel or a neighbour.
    let mut input = vec![SENTINEL; IN_OFF + cells + PAD];
    for (k, x) in input[IN_OFF..IN_OFF + cells].iter_mut().enumerate() {
        *x = k as f32 * 3.0 + 0.5;
    }
    let out_len = OUT_OFF + cells + PAD;
    let din = DeviceBuffer::from_slice(&ctx, &input).expect("upload");
    let fill = vec![SENTINEL; out_len];
    let dout0 = DeviceBuffer::from_slice(&ctx, &fill).expect("alloc out0");
    let dout1 = DeviceBuffer::from_slice(&ctx, &fill).expect("alloc out1");
    let (pin, pout0, pout1) = (din.as_raw(), dout0.as_raw(), dout1.as_raw());
    let n = cells as i64;
    let (sh0, sh1) = (ROWS as i64, COLS as i64);
    let (s0, s1) = (COLS as i64, 1i64);
    let (off0, offo) = (IN_OFF as i64, OUT_OFF as i64);
    // SAFETY: the kernel is `(const float* in0, float* out0, float* out1, long long shape0, shape1, s0_0, s0_1, so0_0, so0_1,
    // so1_0, so1_1, off0, offo, n)` (the emitted source is printed on a mismatch); the buffers outlive the launch, which is
    // synchronized, and each offset keeps every access inside its padded buffer.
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
            .arg(&s0)
            .arg(&s1)
            .arg(&s0)
            .arg(&s1)
            .arg(&s0)
            .arg(&s1)
            .arg(&off0)
            .arg(&offo)
            .arg(&n)
            .launch()
            .unwrap_or_else(|e| panic!("launch: {e}\n{}", kernel.source));
    }
    stream.synchronize().expect("sync");
    let mut got0 = vec![0f32; out_len];
    let mut got1 = vec![0f32; out_len];
    dout0.copy_to_host(&mut got0).expect("download out0");
    dout1.copy_to_host(&mut got1).expect("download out1");
    for k in 0..cells {
        let x = input[IN_OFF + k];
        assert_eq!(
            got0[OUT_OFF + k],
            x + 1.0,
            "out0 cell {k}\n{}",
            kernel.source
        );
        assert_eq!(
            got1[OUT_OFF + k],
            x * 2.0,
            "out1 cell {k}\n{}",
            kernel.source
        );
    }
    for (name, got) in [("out0", &got0), ("out1", &got1)] {
        assert!(
            got[..OUT_OFF].iter().all(|v| *v == SENTINEL),
            "{name}: padding before the offset was written"
        );
        assert!(
            got[OUT_OFF + cells..].iter().all(|v| *v == SENTINEL),
            "{name}: padding after the cells was written"
        );
    }
}
