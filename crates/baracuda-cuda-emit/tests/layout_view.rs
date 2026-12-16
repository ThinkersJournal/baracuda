// SPDX-License-Identifier: MIT OR Apache-2.0
//! An input read through `View::Layout` (explicit strides) or `View::Nested` (mixed-radix modes) lowers on the strided
//! elementwise schedule and reads the elements the view names. Each case runs the generated kernel on the device and
//! compares every output element with an address computed on the host from the view's own definition.
//!
//! Run with `cargo gpu-test -p baracuda-cuda-emit --features nvrtc,device-tests --test layout_view`.
#![cfg(all(feature = "nvrtc", feature = "device-tests"))]

use baracuda_cuda_emit::{Cuda, NvrtcCompiler};
use baracuda_driver::{Context, Device, DeviceBuffer, Module, Stream, init};
use unpopped::ir::{OpDef, View, input, konst};
use unpopped::jit::Compiler;
use unpopped::try_generate;
use unpopped_vocab::{ArchSku, ElementKind, OpCategory, OperandDesc, structure_key};

const ROWS: usize = 4;
const COLS: usize = 3;

/// `out = in0 + 1`, read through `view`.
fn op(view: View) -> OpDef {
    OpDef::elementwise(
        "layout_view_add1",
        1,
        &[ElementKind::F32],
        input(0) + konst(1.0),
    )
    .with_views(vec![view])
}

fn generate(view: View) -> unpopped::backend::GeneratedKernel {
    // The key's strides are the operand's own; a `Layout` / `Nested` view ignores them.
    let src = OperandDesc::new(
        2,
        &[ROWS as i64, COLS as i64],
        &[COLS as i64, 1],
        ElementKind::F32,
        256,
    );
    let out = OperandDesc::new(
        2,
        &[ROWS as i64, COLS as i64],
        &[COLS as i64, 1],
        ElementKind::F32,
        256,
    );
    let key = structure_key(OpCategory::UnaryElementwise, &[src, out], ArchSku::Sm89);
    try_generate(&op(view), &key, &Cuda).expect("generate")
}

/// Run the kernel over `data` (the backing buffer the view indexes) and return the `ROWS x COLS` output.
fn run(kernel: &unpopped::backend::GeneratedKernel, data: &[f32]) -> Vec<f32> {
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
    let dout = DeviceBuffer::<f32>::zeros(&ctx, ROWS * COLS).expect("alloc out");
    let (pin, pout) = (din.as_raw(), dout.as_raw());
    let n = (ROWS * COLS) as i64;
    let (sh0, sh1) = (ROWS as i64, COLS as i64);
    // The operand's own strides, unused by a Layout / Nested view, and the output's.
    let (s0_0, s0_1, so_0, so_1) = (COLS as i64, 1i64, COLS as i64, 1i64);
    // SAFETY: the kernel is `(const float* in0, float* out, long long shape0, shape1, s0_0, s0_1, so_0, so_1, n)`
    // (the emitted source is printed on a mismatch); the buffers outlive the launch, which is synchronized.
    unsafe {
        func.launch()
            .grid((1, 1, 1))
            .block((64, 1, 1))
            .stream(&stream)
            .arg(&pin)
            .arg(&pout)
            .arg(&sh0)
            .arg(&sh1)
            .arg(&s0_0)
            .arg(&s0_1)
            .arg(&so_0)
            .arg(&so_1)
            .arg(&n)
            .launch()
            .unwrap_or_else(|e| panic!("launch: {e}\n{}", kernel.source));
    }
    stream.synchronize().expect("sync");
    let mut got = vec![0f32; ROWS * COLS];
    dout.copy_to_host(&mut got).expect("download");
    got
}

/// Distinct values, so a wrong address cannot read the right number.
fn backing(len: usize) -> Vec<f32> {
    (0..len).map(|i| i as f32 * 3.0 + 0.5).collect()
}

#[test]
fn a_layout_view_reads_a_strided_slice() {
    // Iteration [4, 3]; row stride 7, column stride 2: element (r, c) is at 7r + 2c.
    let (rs, cs) = (7i64, 2i64);
    let view = View::Layout {
        shape: vec![ROWS as i64, COLS as i64],
        stride: vec![rs, cs],
    };
    let data = backing(30);
    let kernel = generate(view);
    let got = run(&kernel, &data);
    for r in 0..ROWS {
        for c in 0..COLS {
            let addr = r as i64 * rs + c as i64 * cs;
            assert_eq!(
                got[r * COLS + c],
                data[addr as usize] + 1.0,
                "({r}, {c})\n{}",
                kernel.source
            );
        }
    }
}

#[test]
fn a_layout_view_with_a_zero_stride_repeats_a_row() {
    // Column stride 0: every column of a row reads the same element.
    let view = View::Layout {
        shape: vec![ROWS as i64, COLS as i64],
        stride: vec![5, 0],
    };
    let data = backing(30);
    let got = run(&generate(view), &data);
    for r in 0..ROWS {
        for c in 0..COLS {
            assert_eq!(got[r * COLS + c], data[r * 5] + 1.0, "({r}, {c})");
        }
    }
}

#[test]
fn a_nested_view_splits_an_axis_into_modes() {
    // Axis 0 (extent 4) is two modes, fastest first: (2, stride 1) then (2, stride 10), so row r reads
    // `(r % 2) * 1 + (r / 2) * 10`. Axis 1 (extent 3) is one mode of stride 3.
    let view = View::Nested {
        axes: vec![vec![(2, 1), (2, 10)], vec![(3, 3)]],
    };
    let data = backing(40);
    let kernel = generate(view);
    let got = run(&kernel, &data);
    for r in 0..ROWS {
        for c in 0..COLS {
            let addr = (r % 2) + (r / 2) * 10 + c * 3;
            assert_eq!(
                got[r * COLS + c],
                data[addr] + 1.0,
                "({r}, {c})\n{}",
                kernel.source
            );
        }
    }
}
