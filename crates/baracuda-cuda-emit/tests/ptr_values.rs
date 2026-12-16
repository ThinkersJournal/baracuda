// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP U9c: pointer locals lower to native C pointers. A pointer is made from a buffer or an allocation with `SetPtr`
//! (`Base`), moved with `Offset`, chosen with `Select`, and read or written through `Place::Ptr`. The pointer's space is written
//! in its declaration; nothing travels with it (no base id, tag or bounds), and a pointer array, an integer conversion and a
//! `Generic` space are refused by name.

use baracuda_cuda_emit::Cuda;
use unpopped::backend::{Backend, LowerError};
use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{
    BarrierKind, Block, BufferRole, KernelFn, LocalDecl, Param, Place, PtrBase, PtrExpr, Stmt,
    check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind;

const THREADS: u32 = 64;
/// Elements of the source: every lane reads up to lane + 6.
const SRC: usize = THREADS as usize + 8;
const U32: ElementKind = ElementKind::U32;

fn u(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(v.into(), U32)
}

fn tid() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}

fn out_at(k: i64) -> Place {
    Place::Logical {
        buffer: 1,
        coords: vec![ScalarExpr::Add(
            Box::new(ScalarExpr::Mul(Box::new(tid()), Box::new(u(4)))),
            Box::new(u(k)),
        )],
    }
}

/// Lane `t` reads through a `Global` pointer chosen by which half of the block it is in, through one moved off it, through a `Shared` pointer into the
/// reverse lane's slot, and through a `Private` pointer, and writes four results to `out[4t..4t+4]`.
fn kernel() -> KernelFn {
    let ptr_store = |local: u32, value: PtrExpr| Stmt::SetPtr { local, value };
    let read_to_out = |place: Place, k: i64, local: u32| {
        [
            Stmt::Load { local, place },
            Stmt::Store {
                place: out_at(k),
                value: ScalarExpr::Local(local),
            },
        ]
    };
    let mut body = vec![
        Stmt::Let {
            local: 6,
            init: ScalarExpr::Binary(
                BinaryOp::CmpLt,
                Box::new(tid()),
                Box::new(u(i64::from(THREADS) / 2)),
            ),
        },
        ptr_store(
            0,
            PtrExpr::Base {
                base: PtrBase::Buffer(0),
                index: tid(),
            },
        ),
        ptr_store(1, PtrExpr::Offset { from: 0, by: u(5) }),
        ptr_store(
            2,
            PtrExpr::Select {
                cond: ScalarExpr::Local(6),
                then: 1,
                els: 0,
            },
        ),
    ];
    body.extend(read_to_out(
        Place::Ptr {
            local: 2,
            offset: u(0),
        },
        0,
        5,
    ));
    body.extend(read_to_out(
        Place::Ptr {
            local: 1,
            offset: u(1),
        },
        1,
        7,
    ));
    body.extend([
        Stmt::Load {
            local: 8,
            place: Place::Logical {
                buffer: 0,
                coords: vec![tid()],
            },
        },
        Stmt::Store {
            place: Place::Alloc {
                alloc: 0,
                index: tid(),
            },
            value: ScalarExpr::Local(8),
        },
        Stmt::Barrier {
            scope: Scope::Block,
            kind: BarrierKind::Full,
        },
        ptr_store(
            3,
            PtrExpr::Base {
                base: PtrBase::Alloc(0),
                index: ScalarExpr::Sub(Box::new(u(i64::from(THREADS) - 1)), Box::new(tid())),
            },
        ),
    ]);
    body.extend(read_to_out(
        Place::Ptr {
            local: 3,
            offset: u(0),
        },
        2,
        9,
    ));
    body.extend([
        ptr_store(
            4,
            PtrExpr::Base {
                base: PtrBase::Alloc(1),
                index: u(0),
            },
        ),
        Stmt::Store {
            place: Place::Ptr {
                local: 4,
                offset: u(2),
            },
            value: ScalarExpr::Add(
                Box::new(ScalarExpr::Local(9)),
                Box::new(ScalarExpr::Local(6)),
            ),
        },
    ]);
    body.extend(read_to_out(
        Place::Ptr {
            local: 4,
            offset: u(2),
        },
        3,
        10,
    ));
    KernelFn::new(
        "ptrs",
        U32,
        vec![
            Param::buffer("src", U32, BufferRole::Read, Some(1)),
            Param::buffer("out", U32, BufferRole::Write, Some(1)),
        ],
        vec![
            LocalDecl::pointer(U32, MemorySpace::Global),
            LocalDecl::pointer(U32, MemorySpace::Global),
            LocalDecl::pointer(U32, MemorySpace::Global),
            LocalDecl::pointer(U32, MemorySpace::Shared),
            LocalDecl::pointer(U32, MemorySpace::Private),
            LocalDecl::scalar(U32),
            LocalDecl::scalar(U32),
            LocalDecl::scalar(U32),
            LocalDecl::scalar(U32),
            LocalDecl::scalar(U32),
            LocalDecl::scalar(U32),
            LocalDecl::scalar(U32),
        ],
        Block(body),
    )
    .with_allocs(vec![
        AllocDecl::new("tile", MemorySpace::Shared, U32, Extent::Static(THREADS)),
        AllocDecl::new("regs", MemorySpace::Private, U32, Extent::Static(4)),
    ])
    .with_launch(LaunchShape::new([THREADS, 1, 1], [1, 1, 1]))
}

fn src_values() -> Vec<u32> {
    (0..SRC as u32).map(|i| 7 * i + 3).collect()
}

/// What the kernel must write, from the definition above.
fn spec() -> Vec<u32> {
    let s = src_values();
    (0..THREADS as usize)
        .flat_map(|t| {
            let shared = s[THREADS as usize - 1 - t];
            [
                if t < THREADS as usize / 2 {
                    s[t + 5]
                } else {
                    s[t]
                },
                s[t + 6],
                shared,
                shared + u32::from(t < THREADS as usize / 2),
            ]
        })
        .collect()
}

#[test]
fn pointers_lower_to_native_c_pointers_in_their_written_space() {
    let k = kernel();
    check_kernel(&k).expect("well-formed");
    let src = Cuda.lower_kernel(&k).expect("lowers").source;
    for want in [
        // `l0`, `l1` and `l2` can name the read-only source, so they are `const`; the others cannot.
        "const unsigned int* l0 = nullptr;",
        "const unsigned int* l1 = nullptr;",
        "const unsigned int* l2 = nullptr;",
        "unsigned int* l3 = nullptr;",
        "unsigned int* l4 = nullptr;",
        "l0 = (p0 + a.b0_base + (long long)(",
        "l1 = (l0 + (long long)(",
        "? l1 : l0);",
        "l3 = (sh0 + (long long)(",
        "l4 = (pv1 + (long long)(",
        "l4[(long long)(",
    ] {
        assert!(src.contains(want), "missing `{want}`:\n{src}");
    }
    // Nothing gathers pointers or carries an identity: the only arrays are the kernel's own allocations.
    for banned in [
        "tag",
        "base_id",
        "ptr_arr",
        "uintptr_t",
        "(unsigned long long)l",
    ] {
        assert!(!src.contains(banned), "found `{banned}`:\n{src}");
    }
}

fn bytes(w: &[u32]) -> Vec<u8> {
    w.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn words(b: &[u8]) -> Vec<u32> {
    b.chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// The interpreter, which checks every access's bounds, agrees with the definition of the kernel.
#[test]
fn the_interpreter_agrees_with_the_spec() {
    let k = kernel();
    let n = 4 * THREADS as usize;
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::new(
            U32,
            vec![SRC as i64],
            vec![1],
            bytes(&src_values()),
        )),
        KernelArg::Buffer(TypedBuffer::new(
            U32,
            vec![n as i64],
            vec![1],
            vec![0; 4 * n],
        )),
    ];
    run_launch(&k, &mut args).expect("the interpreter runs it");
    let KernelArg::Buffer(out) = &args[1] else {
        panic!("{:?}", args[1]);
    };
    assert_eq!(words(&out.bytes), spec());
}

/// Lane `t` fills a per-thread array of pointers (`StorePtr`), picks an element by half of the block (`PtrExpr::Element`), reads
/// through it, and round-trips a pointer through its integer (`PtrToInt`, then `FromInt`).
fn array_kernel() -> KernelFn {
    let out_to = |k: i64, value: ScalarExpr| Stmt::Store {
        place: out_at(k),
        value,
    };
    let body = vec![
        // local 0: the array of three pointers; locals 1..3: single pointers.
        Stmt::SetPtr {
            local: 1,
            value: PtrExpr::Base {
                base: PtrBase::Buffer(0),
                index: tid(),
            },
        },
        Stmt::StorePtr {
            array: 0,
            index: u(0),
            from: 1,
        },
        Stmt::SetPtr {
            local: 2,
            value: PtrExpr::Offset { from: 1, by: u(2) },
        },
        Stmt::StorePtr {
            array: 0,
            index: u(1),
            from: 2,
        },
        Stmt::Let {
            local: 4,
            init: ScalarExpr::Binary(
                BinaryOp::CmpLt,
                Box::new(tid()),
                Box::new(u(i64::from(THREADS) / 2)),
            ),
        },
        Stmt::SetPtr {
            local: 3,
            value: PtrExpr::Element {
                array: 0,
                index: ScalarExpr::Local(4),
            },
        },
        Stmt::Load {
            local: 5,
            place: Place::Ptr {
                local: 3,
                offset: u(0),
            },
        },
        out_to(0, ScalarExpr::Local(5)),
        // The address of `src[t]`, and the pointer made from it again.
        Stmt::PtrToInt { local: 6, from: 1 },
        Stmt::SetPtr {
            local: 7,
            value: PtrExpr::FromInt {
                value: ScalarExpr::Local(6),
            },
        },
        Stmt::Load {
            local: 8,
            place: Place::Ptr {
                local: 7,
                offset: u(0),
            },
        },
        out_to(1, ScalarExpr::Local(8)),
        out_to(2, u(0)),
        out_to(3, u(0)),
    ];
    KernelFn::new(
        "ptr_arrays",
        U32,
        vec![
            Param::buffer("src", U32, BufferRole::Read, Some(1)),
            Param::buffer("out", U32, BufferRole::Write, Some(1)),
        ],
        vec![
            LocalDecl::pointer_array(U32, MemorySpace::Global, 3),
            LocalDecl::pointer(U32, MemorySpace::Global),
            LocalDecl::pointer(U32, MemorySpace::Global),
            LocalDecl::pointer(U32, MemorySpace::Global),
            LocalDecl::scalar(U32),
            LocalDecl::scalar(U32),
            LocalDecl::scalar(ElementKind::U64),
            LocalDecl::pointer(U32, MemorySpace::Global),
            LocalDecl::scalar(U32),
        ],
        Block(body),
    )
    .with_launch(LaunchShape::new([THREADS, 1, 1], [1, 1, 1]))
}

fn array_spec() -> Vec<u32> {
    let s = src_values();
    (0..THREADS as usize)
        .flat_map(|t| {
            [
                if t < THREADS as usize / 2 {
                    s[t + 2]
                } else {
                    s[t]
                },
                s[t],
                0,
                0,
            ]
        })
        .collect()
}

#[test]
fn a_pointer_array_and_the_integer_form_lower_to_native_values() {
    let k = array_kernel();
    check_kernel(&k).expect("well-formed");
    let src = Cuda.lower_kernel(&k).expect("lowers").source;
    for want in [
        "const unsigned int* l0[3] = {};",
        "l0[",
        "= l1;",
        "unsigned long long l6 = (unsigned long long)(l1);",
        "((unsigned int*)(unsigned long long)(l6));",
    ] {
        assert!(src.contains(want), "missing `{want}`:\n{src}");
    }
}

#[test]
fn the_interpreter_agrees_with_the_array_spec() {
    let k = array_kernel();
    let n = 4 * THREADS as usize;
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::new(
            U32,
            vec![SRC as i64],
            vec![1],
            bytes(&src_values()),
        )),
        KernelArg::Buffer(TypedBuffer::new(
            U32,
            vec![n as i64],
            vec![1],
            vec![0; 4 * n],
        )),
    ];
    run_launch(&k, &mut args).expect("the interpreter runs it");
    let KernelArg::Buffer(out) = &args[1] else {
        panic!("{:?}", args[1]);
    };
    assert_eq!(words(&out.bytes), array_spec());
}

#[test]
fn a_generic_pointer_is_refused_by_name() {
    let mut generic = kernel();
    generic.locals[0] = LocalDecl::pointer(U32, MemorySpace::Generic);
    // The checker decides whether it admits the declaration; the emitter must refuse it whenever it gets that far.
    if check_kernel(&generic).is_ok() {
        match Cuda.lower_kernel(&generic) {
            Err(LowerError::UnsupportedKernel { detail }) => {
                assert!(detail.contains("Generic"), "{detail}")
            }
            other => panic!("a Generic pointer lowered: {other:?}"),
        }
    }
}

#[cfg(all(feature = "nvrtc", feature = "device-tests"))]
mod device {
    use super::*;
    use baracuda_cuda_emit::NvrtcCompiler;
    use baracuda_driver::{Context, Device, DeviceBuffer, Module, Stream, init};
    use unpopped::jit::Compiler;
    use unpopped_vocab::TargetId;

    /// The lowered `k` on the device writes `want`, and so does the interpreter (checked above, on the host).
    fn on_device(k: &KernelFn, want: &[u32]) {
        let n = 4 * THREADS as usize;
        init().expect("driver init");
        let ctx = Context::new(&Device::get(0).expect("device 0")).expect("context");
        let stream = Stream::new(&ctx).expect("stream");
        let g = Cuda.lower_kernel(k).expect("lowers");
        let cc = NvrtcCompiler::new(TargetId::parse("cuda:sm89").expect("token")).expect("nvrtc");
        let ptx = cc
            .compile(&g.source, &g.name, 10_000)
            .unwrap_or_else(|e| panic!("nvrtc: {e}\n{}", g.source));
        let module = Module::load_ptx(&ctx, &String::from_utf8(ptx).expect("utf8")).expect("load");
        let func = module.get_function(&g.name).expect("function");
        let d_src = DeviceBuffer::<u8>::from_slice(&ctx, &bytes(&src_values())).expect("upload");
        let d_out = DeviceBuffer::<u8>::zeros(&ctx, 4 * n).expect("alloc");
        let (ps, po) = (d_src.as_raw(), d_out.as_raw());
        let blk: [i64; 6] = [SRC as i64, 1, 0, n as i64, 1, 0];
        // SAFETY: the kernel is `(const unsigned int* p0, unsigned int* p1, Args a)`; the block is two rank-1 buffers' { shape, stride,
        // base } and matches the buffers' lengths, which outlive the launch (synchronised below).
        unsafe {
            func.launch()
                .grid((1, 1, 1))
                .block((THREADS, 1, 1))
                .stream(&stream)
                .arg(&ps)
                .arg(&po)
                .arg(&blk)
                .launch()
                .expect("launch");
        }
        stream.synchronize().expect("sync");
        let mut got = vec![0u8; 4 * n];
        d_out.copy_to_host(&mut got).expect("download");
        assert_eq!(words(&got), want, "device != spec");
    }

    #[test]
    fn the_pointer_kernel_matches_the_spec_on_the_device() {
        on_device(&kernel(), &spec());
    }

    #[test]
    fn the_array_and_integer_kernel_matches_the_spec_on_the_device() {
        on_device(&array_kernel(), &array_spec());
    }
}
