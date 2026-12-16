// SPDX-License-Identifier: MIT OR Apache-2.0
//! `ScalarExpr::IntOp3`: every operation lowers to its instruction, and on a device each agrees with the interpreter lane by
//! lane over edge and mixed operands. The kernels are straight-line: each lane applies each operation once.

use baracuda_cuda_emit::Cuda;
use unpopped::backend::Backend;
use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::{DpxOp, DpxType, IntOp3, PrmtMode, ScalarExpr};
use unpopped::kernel::{Block, BufferRole, KernelFn, Param, Place, Stmt, check_kernel};
use unpopped_vocab::ElementKind;

const THREADS: usize = 256;

fn u(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(v.into(), ElementKind::U32)
}

fn ops() -> Vec<IntOp3> {
    let mut v: Vec<IntOp3> = [0x00, 0x96, 0xca, 0xe8, 0x1b, 0xff]
        .into_iter()
        .map(IntOp3::Lop3)
        .collect();
    v.extend(
        [
            PrmtMode::Bytes,
            PrmtMode::F4e,
            PrmtMode::B4e,
            PrmtMode::Rc8,
            PrmtMode::Ecl,
            PrmtMode::Ecr,
            PrmtMode::Rc16,
        ]
        .map(IntOp3::Prmt),
    );
    for left in [true, false] {
        v.extend([true, false].map(|clamp| IntOp3::FunnelShift { left, clamp }));
    }
    for signed in [true, false] {
        v.extend([2, 4, 8, 16].map(|bits| IntOp3::PackSat { signed, bits }));
    }
    for a_signed in [true, false] {
        v.extend([true, false].map(|b_signed| IntOp3::Dp4a { a_signed, b_signed }));
    }
    v.extend([true, false].map(|signed| IntOp3::Bfe { signed }));
    v.push(IntOp3::Bfi);
    v.extend([true, false].map(|signed| IntOp3::MadHi { signed }));
    for op in [DpxOp::Max3, DpxOp::Min3, DpxOp::AddMax, DpxOp::AddMin] {
        v.extend(
            [
                DpxType::U32,
                DpxType::S32,
                DpxType::S32Relu,
                DpxType::U16x2,
                DpxType::S16x2,
                DpxType::S16x2Relu,
            ]
            .map(|ty| IntOp3::Dpx(op, ty)),
        );
    }
    v
}

/// The operand types: `a` and `b` are `I32` (`cvt.pack` takes signed words; the others take either), `c` is `U32`.
const OPERANDS: [ElementKind; 3] = [ElementKind::I32, ElementKind::I32, ElementKind::U32];

/// Buffers 0..3 are the operands `a`, `b`, `c`; lane `i` writes operation `j` to element `j * THREADS + i` of buffer 3.
fn kernel(ops: &[IntOp3]) -> KernelFn {
    let lane = || ScalarExpr::Exec(ExecId::ThreadIdx(0));
    let load = |b: u32| Place::Logical {
        buffer: b,
        coords: vec![lane()],
    };
    let mut body: Vec<Stmt> = (0..3)
        .map(|b| Stmt::Load {
            local: b,
            place: load(b),
        })
        .collect();
    body.extend(ops.iter().enumerate().map(|(j, &op)| Stmt::Store {
        place: Place::Logical {
            buffer: 3,
            coords: vec![ScalarExpr::Add(
                Box::new(u((j * THREADS) as i64)),
                Box::new(lane()),
            )],
        },
        value: ScalarExpr::IntOp3(
            op,
            Box::new(ScalarExpr::Local(0)),
            Box::new(ScalarExpr::Local(1)),
            Box::new(ScalarExpr::Local(2)),
        ),
    }));
    KernelFn::new(
        "int3",
        ElementKind::U32,
        vec![
            Param::buffer("a", OPERANDS[0], BufferRole::Read, Some(1)),
            Param::buffer("b", OPERANDS[1], BufferRole::Read, Some(1)),
            Param::buffer("c", OPERANDS[2], BufferRole::Read, Some(1)),
            Param::buffer("out", ElementKind::U32, BufferRole::Write, Some(1)),
        ],
        OPERANDS.map(unpopped::kernel::LocalDecl::scalar).to_vec(),
        Block(body),
    )
    .with_launch(LaunchShape::new([THREADS as u32, 1, 1], [1, 1, 1]))
}

#[test]
fn every_operation_lowers_to_its_instruction() {
    let ops = ops();
    let k = kernel(&ops);
    check_kernel(&k).expect("well-formed");
    let src = Cuda.lower_kernel(&k).expect("lowers").source;
    for want in [
        "lop3.b32 %0, %1, %2, %3, 150;",
        "prmt.b32 %0, %1, %2, %3;",
        "prmt.b32.rc16 %0, %1, %2, %3;",
        "shf.l.clamp.b32 %0, %1, %2, %3;",
        "shf.r.wrap.b32 %0, %1, %2, %3;",
        "cvt.pack.sat.s16.s32 %0, %1, %2;",
        "cvt.pack.sat.u4.s32.b32 %0, %1, %2, %3;",
        "dp4a.s32.u32 %0, %1, %2, %3;",
        "bfe.s32 %0, %1, %2, %3;",
        "bfi.b32 %0, %1, %2, %3, %4;",
        "mad.hi.u32 %0, %1, %2, %3;",
        "__vimax3_s32(",
        "__viaddmin_s16x2_relu(",
        "#error \"dp4a needs sm_61 or newer\"",
    ] {
        assert!(src.contains(want), "missing `{want}`:\n{src}");
    }
}

#[cfg(all(feature = "nvrtc", feature = "device-tests"))]
mod device {
    use super::*;
    use baracuda_cuda_emit::NvrtcCompiler;
    use baracuda_driver::{Context, Device, DeviceBuffer, Module, Stream, init};
    use unpopped::jit::Compiler;
    use unpopped::oracle::TypedBuffer;
    use unpopped::oracle::kernel_eval::KernelArg;
    use unpopped::oracle::kernel_launch::run_launch_with_subgroup;
    use unpopped_vocab::TargetId;

    /// Edge words first, then a fixed xorshift sequence; `order` gives the three operands different orders.
    fn operand(order: u32) -> Vec<u32> {
        const EDGES: [u32; 16] = [
            0,
            1,
            31,
            32,
            33,
            0xff,
            0x100,
            0x7fff,
            0x8000,
            0xffff,
            0x0001_0000,
            0x7fff_ffff,
            0x8000_0000,
            0x8000_7fff,
            0xffff_fffe,
            0xffff_ffff,
        ];
        let mut x = 0x9e37_79b9u32 ^ order;
        (0..THREADS)
            .map(|i| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                if i < 64 {
                    EDGES[(i * (2 * order as usize + 1) + i / 16 * order as usize) % 16]
                } else {
                    x
                }
            })
            .collect()
    }

    fn bytes(w: &[u32]) -> Vec<u8> {
        w.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn words(b: &[u8]) -> Vec<u32> {
        b.chunks(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    #[test]
    fn every_operation_matches_the_interpreter_on_the_device() {
        let ops = ops();
        let k = kernel(&ops);
        let n = THREADS * ops.len();
        let inputs = [operand(0), operand(1), operand(2)];
        let mut args: Vec<KernelArg> = inputs
            .iter()
            .zip(OPERANDS)
            .map(|(w, t)| {
                KernelArg::Buffer(TypedBuffer::new(t, vec![THREADS as i64], vec![1], bytes(w)))
            })
            .collect();
        args.push(KernelArg::Buffer(TypedBuffer::new(
            ElementKind::U32,
            vec![n as i64],
            vec![1],
            vec![0; 4 * n],
        )));
        run_launch_with_subgroup(&k, &mut args, Some(32)).expect("interpreter");
        let want = match &args[3] {
            KernelArg::Buffer(b) => words(&b.bytes),
            other => panic!("{other:?}"),
        };

        init().expect("driver init");
        let ctx = Context::new(&Device::get(0).expect("device 0")).expect("context");
        let stream = Stream::new(&ctx).expect("stream");
        let cc = NvrtcCompiler::new(TargetId::parse("cuda:sm89").expect("token")).expect("nvrtc");
        let l = Cuda.lower_kernel(&k).expect("lowers");
        let ptx = cc
            .compile(&l.source, &l.name, 10_000)
            .unwrap_or_else(|e| panic!("{e}\n{}", l.source));
        let module = Module::load_ptx(&ctx, &String::from_utf8(ptx).expect("utf8")).expect("load");
        let func = module.get_function(&l.name).expect("function");
        let d_in: Vec<_> = inputs
            .iter()
            .map(|w| DeviceBuffer::<u8>::from_slice(&ctx, &bytes(w)).expect("upload"))
            .collect();
        let d_out = DeviceBuffer::<u8>::zeros(&ctx, 4 * n).expect("alloc");
        let (pa, pb, pc, po) = (
            d_in[0].as_raw(),
            d_in[1].as_raw(),
            d_in[2].as_raw(),
            d_out.as_raw(),
        );
        let t = THREADS as i64;
        let blk: [i64; 12] = [t, 1, 0, t, 1, 0, t, 1, 0, n as i64, 1, 0];
        // SAFETY: the kernel takes four `unsigned int*` and an argument block of 12 x i64 (four rank-1 buffers, pinned by the
        // source's static_assert); the buffers have the lengths the block states and outlive the launch (synchronised below).
        unsafe {
            func.launch()
                .grid((1, 1, 1))
                .block((THREADS as u32, 1, 1))
                .stream(&stream)
                .arg(&pa)
                .arg(&pb)
                .arg(&pc)
                .arg(&po)
                .arg(&blk)
                .launch()
                .expect("launch");
        }
        stream.synchronize().expect("sync");
        let mut got = vec![0u8; 4 * n];
        d_out.copy_to_host(&mut got).expect("download");
        let got = words(&got);
        assert_eq!((got.len(), want.len()), (n, n));
        let mut wrong: Vec<String> = Vec::new();
        for (j, op) in ops.iter().enumerate() {
            let at = |i: usize| j * THREADS + i;
            if let Some(i) = (0..THREADS).find(|&i| got[at(i)] != want[at(i)]) {
                wrong.push(format!(
                    "{op:?} lane {i} ({:#x}, {:#x}, {:#x}): device {:#010x}, interpreter {:#010x}",
                    inputs[0][i],
                    inputs[1][i],
                    inputs[2][i],
                    got[at(i)],
                    want[at(i)]
                ));
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
        eprintln!(
            "IntOp3: {} operations, {n} lane results compared",
            ops.len()
        );
    }
}
