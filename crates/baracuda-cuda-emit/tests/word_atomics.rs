// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP U115: a 32-bit compare-and-swap on the word that holds a 16-bit element, as the lifted half-precision add writes it.
//! `AtomicCas` on a raw `U32` place over a `U16` buffer lowers to CUDA's `atomicCAS` at the byte offset the IR states; the offset
//! is masked in the IR (`BitAnd`), never in the emitter, and the base address is untouched. Two lanes share each word, and each
//! adds one to its own half eight times through the compare-and-swap loop, so a lost update would show in the final counts.

use baracuda_cuda_emit::Cuda;
use unpopped::backend::{Backend, LowerError};
use unpopped::exec::{ExecId, LaunchShape, Scope};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, KernelFn, LocalDecl, MemoryOrder, Param, Place, Stmt, Unroll, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind;

const THREADS: u32 = 64;
const ROUNDS: i64 = 8;
const U32: ElementKind = ElementKind::U32;

fn u(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(v.into(), U32)
}

fn tid() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}

fn bin(op: BinaryOp, a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Binary(op, Box::new(a), Box::new(b))
}

fn kernel(order: MemoryOrder, scope: Scope) -> KernelFn {
    let local = ScalarExpr::Local;
    let cas = Stmt::AtomicCas {
        place: Place::Raw {
            buffer: 0,
            // Two elements share a word: the word's byte offset is `2 t` with the low two bits cleared.
            byte_offset: bin(
                BinaryOp::BitAnd,
                ScalarExpr::Mul(Box::new(tid()), Box::new(u(2))),
                u(0xFFFF_FFFC),
            ),
            elem: U32,
        },
        expected: local(2),
        desired: ScalarExpr::Add(Box::new(local(2)), Box::new(local(1))),
        old: Some(4),
        order,
        scope,
    };
    let retry = Stmt::If {
        cond: bin(BinaryOp::CmpEq, local(4), local(2)),
        then: Block(vec![Stmt::Assign {
            local: 3,
            value: u(1),
        }]),
        els: Block(vec![Stmt::Assign {
            local: 2,
            value: local(4),
        }]),
    };
    let one_add = vec![
        Stmt::Let {
            local: 2,
            init: u(0),
        },
        Stmt::Let {
            local: 3,
            init: u(0),
        },
        Stmt::While {
            cond: bin(BinaryOp::CmpEq, local(3), u(0)),
            body: Block(vec![cas, retry]),
        },
    ];
    KernelFn::new(
        "word_add",
        U32,
        vec![Param::buffer(
            "h",
            ElementKind::U16,
            BufferRole::ReadWrite,
            Some(1),
        )],
        vec![
            LocalDecl::scalar(U32), // 0: the loop counter
            LocalDecl::scalar(U32), // 1: what this lane adds: 1 to the low half, 65536 to the high half
            LocalDecl::scalar(U32), // 2: the word as last seen
            LocalDecl::scalar(U32), // 3: done
            LocalDecl::scalar(U32), // 4: the word the compare-and-swap found
        ],
        Block(vec![
            Stmt::Let {
                local: 1,
                init: ScalarExpr::Add(
                    Box::new(u(1)),
                    Box::new(ScalarExpr::Mul(
                        Box::new(u(65535)),
                        Box::new(bin(BinaryOp::BitAnd, tid(), u(1))),
                    )),
                ),
            },
            Stmt::For {
                local: 0,
                start: u(0),
                end: u(ROUNDS),
                step: u(1),
                unroll: Unroll::None,
                body: Block(one_add),
            },
        ]),
    )
    .with_launch(LaunchShape::new([THREADS, 1, 1], [1, 1, 1]))
}

#[test]
fn a_word_compare_and_swap_lowers_to_atomic_cas_at_the_stated_offset() {
    let k = kernel(MemoryOrder::Relaxed, Scope::Device);
    check_kernel(&k).expect("well-formed");
    let src = Cuda.lower_kernel(&k).expect("lowers").source;
    for want in [
        "atomicCAS(",
        " & ",
        "(const char*)(p0 + a.b0_base) + ",
        "% (long long)sizeof(unsigned int) != 0",
        "* (long long)sizeof(unsigned short)) __trap();",
    ] {
        assert!(src.contains(want), "missing `{want}`:\n{src}");
    }
    // The address is never masked or rebuilt as an integer in the emitted code: no pointer-to-integer cast at all.
    for banned in ["uintptr_t", "(unsigned long long)(p0", "(size_t)"] {
        assert!(!src.contains(banned), "found `{banned}`:\n{src}");
    }
}

#[test]
fn a_stronger_order_and_a_cluster_scope_are_refused_by_name() {
    // A cluster scope needs a launch that names cluster dimensions, so the checker may refuse that kernel first: count what reached
    // the emitter, and require the stronger order to be one of them.
    let mut reached = Vec::new();
    for (order, scope) in [
        (MemoryOrder::SeqCst, Scope::Device),
        (MemoryOrder::Relaxed, Scope::Cluster),
    ] {
        let k = kernel(order, scope);
        if check_kernel(&k).is_ok() {
            match Cuda.lower_kernel(&k) {
                Err(LowerError::UnsupportedKernel { detail }) => {
                    assert!(detail.contains("AtomicCas"), "{detail}")
                }
                other => panic!("{order:?} at {scope:?} lowered: {other:?}"),
            }
            reached.push(order);
        }
    }
    assert!(reached.contains(&MemoryOrder::SeqCst), "{reached:?}");
}

fn zeros() -> Vec<u8> {
    vec![0; 2 * THREADS as usize]
}

fn halves(b: &[u8]) -> Vec<u16> {
    b.chunks(2)
        .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

#[test]
fn the_interpreter_counts_every_add() {
    let k = kernel(MemoryOrder::Relaxed, Scope::Device);
    let mut args = vec![KernelArg::Buffer(TypedBuffer::new(
        ElementKind::U16,
        vec![i64::from(THREADS)],
        vec![1],
        zeros(),
    ))];
    run_launch(&k, &mut args).expect("the interpreter runs it");
    let KernelArg::Buffer(h) = &args[0] else {
        panic!("{:?}", args[0]);
    };
    assert_eq!(halves(&h.bytes), vec![ROUNDS as u16; THREADS as usize]);
}

#[cfg(all(feature = "nvrtc", feature = "device-tests"))]
mod device {
    use super::*;
    use baracuda_cuda_emit::NvrtcCompiler;
    use baracuda_driver::{Context, Device, DeviceBuffer, Module, Stream, init};
    use unpopped::jit::Compiler;
    use unpopped_vocab::TargetId;

    #[test]
    fn the_device_counts_every_add() {
        let k = kernel(MemoryOrder::Relaxed, Scope::Device);
        init().expect("driver init");
        let ctx = Context::new(&Device::get(0).expect("device 0")).expect("context");
        let stream = Stream::new(&ctx).expect("stream");
        let g = Cuda.lower_kernel(&k).expect("lowers");
        let cc = NvrtcCompiler::new(TargetId::parse("cuda:sm89").expect("token")).expect("nvrtc");
        let ptx = cc
            .compile(&g.source, &g.name, 10_000)
            .unwrap_or_else(|e| panic!("nvrtc: {e}\n{}", g.source));
        let module = Module::load_ptx(&ctx, &String::from_utf8(ptx).expect("utf8")).expect("load");
        let func = module.get_function(&g.name).expect("function");
        let d_h = DeviceBuffer::<u8>::zeros(&ctx, 2 * THREADS as usize).expect("alloc");
        let ph = d_h.as_raw();
        let blk: [i64; 3] = [i64::from(THREADS), 1, 0];
        // SAFETY: the kernel is `(unsigned short* p0, Args a)`; the block is one rank-1 buffer's { shape, stride, base } for the
        // `THREADS` elements the buffer holds, which outlives the launch (synchronised below).
        unsafe {
            func.launch()
                .grid((1, 1, 1))
                .block((THREADS, 1, 1))
                .stream(&stream)
                .arg(&ph)
                .arg(&blk)
                .launch()
                .expect("launch");
        }
        stream.synchronize().expect("sync");
        let mut got = vec![0u8; 2 * THREADS as usize];
        d_h.copy_to_host(&mut got).expect("download");
        assert_eq!(halves(&got), vec![ROUNDS as u16; THREADS as usize]);
    }
}
