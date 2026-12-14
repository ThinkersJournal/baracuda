// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP S5: a `Shared` allocation sized at launch (`Extent::Param`) lowers to `extern __shared__`, and the interface names the
//! scalar parameter that gives its element count. One such allocation per kernel: CUDA has one dynamic shared region.

use baracuda_cuda_emit::Cuda;
use unpopped::backend::{Backend, LowerError};
use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    BarrierKind, Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel,
};
use unpopped_vocab::ElementKind;

const THREADS: u32 = 64;

fn tid() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}

fn scratch(name: &str) -> AllocDecl {
    AllocDecl::new(
        name,
        MemorySpace::Shared,
        ElementKind::U32,
        Extent::Param(1),
    )
}

/// Thread `t` writes `3t + 1` to `scratch[t]`, then after a block barrier reads `scratch[n - 1 - t]` into `out[t]`, where `n` is the
/// launch's element count.
fn kernel(allocs: Vec<AllocDecl>) -> KernelFn {
    let at = |index: ScalarExpr| Place::Alloc { alloc: 0, index };
    let mirrored = ScalarExpr::Sub(
        Box::new(ScalarExpr::Sub(
            Box::new(ScalarExpr::Local(1)),
            Box::new(ScalarExpr::ConstInt(1, ElementKind::U32)),
        )),
        Box::new(tid()),
    );
    let value = ScalarExpr::Add(
        Box::new(ScalarExpr::Mul(
            Box::new(tid()),
            Box::new(ScalarExpr::ConstInt(3, ElementKind::U32)),
        )),
        Box::new(ScalarExpr::ConstInt(1, ElementKind::U32)),
    );
    KernelFn::new(
        "dynsh",
        ElementKind::U32,
        vec![
            Param::buffer("out", ElementKind::U32, BufferRole::Write, Some(1)),
            Param::scalar("n", ElementKind::U32, 1),
        ],
        vec![
            LocalDecl::scalar(ElementKind::U32),
            LocalDecl::scalar(ElementKind::U32),
        ],
        Block(vec![
            Stmt::Store {
                place: at(tid()),
                value,
            },
            Stmt::Barrier {
                scope: Scope::Block,
                kind: BarrierKind::Full,
            },
            Stmt::Load {
                local: 0,
                place: at(mirrored),
            },
            Stmt::Store {
                place: Place::Logical {
                    buffer: 0,
                    coords: vec![tid()],
                },
                value: ScalarExpr::Local(0),
            },
        ]),
    )
    .with_allocs(allocs)
    .with_launch(LaunchShape::new([THREADS, 1, 1], [1, 1, 1]))
}

#[test]
fn a_launch_sized_shared_array_is_extern_and_bounded_by_its_parameter() {
    let k = kernel(vec![scratch("scratch")]);
    check_kernel(&k).expect("well-formed");
    let g = Cuda.lower_kernel(&k).expect("lowers");
    for want in [
        "extern __shared__ unsigned int sh0[];",
        ">= (long long)(a.s1)) __trap();",
    ] {
        assert!(g.source.contains(want), "missing `{want}`:\n{}", g.source);
    }
    let dynamic = &g.interface().expect("an interface").dynamic_shared;
    assert_eq!(dynamic.len(), 1);
    assert_eq!((dynamic[0].alloc, dynamic[0].size_param), (0, 1));
}

#[test]
fn a_second_launch_sized_array_is_refused() {
    let k = kernel(vec![scratch("scratch"), scratch("more")]);
    check_kernel(&k).expect("the checker accepts two");
    match Cuda.lower_kernel(&k) {
        Err(LowerError::UnsupportedKernel { detail }) => {
            assert!(detail.contains("more than one dynamic"), "{detail}")
        }
        other => panic!("{other:?}"),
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
    use unpopped::oracle::kernel_launch::run_launch;
    use unpopped_vocab::TargetId;

    fn spec() -> Vec<u32> {
        (0..THREADS).map(|t| 3 * (THREADS - 1 - t) + 1).collect()
    }

    fn dec(b: &[u8]) -> Vec<u32> {
        b.chunks(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    /// The lowered kernel on the device with `THREADS` elements of dynamic shared memory, the oracle and the spec agree.
    #[test]
    fn the_lowered_kernel_matches_the_oracle_and_the_spec_on_the_device() {
        let k = kernel(vec![scratch("scratch")]);
        let n = THREADS as usize * 4;
        let mut args = vec![
            KernelArg::Buffer(TypedBuffer::new(
                ElementKind::U32,
                vec![i64::from(THREADS)],
                vec![1],
                vec![0; n],
            )),
            KernelArg::Int(i128::from(THREADS)),
        ];
        run_launch(&k, &mut args).expect("the oracle runs it");
        let KernelArg::Buffer(oracle) = &args[0] else {
            panic!("{:?}", args[0]);
        };
        assert_eq!(dec(&oracle.bytes), spec(), "oracle != spec");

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
        let d_out = DeviceBuffer::<u8>::zeros(&ctx, n).expect("alloc");
        let p_out = d_out.as_raw();
        // The emitted `Args_dynsh`: the rank-1 buffer's { shape, stride, base }, then the `u32` `n` padded to 8 bytes (little-endian, so
        // one `i64` spells both).
        let blk: [i64; 4] = [i64::from(THREADS), 1, 0, i64::from(THREADS)];
        // SAFETY: the kernel is `(unsigned int* p0, Args_dynsh a)`, the block matches it, the buffer holds `THREADS` elements, and the
        // dynamic shared bytes are `n` elements.
        unsafe {
            func.launch()
                .grid((1, 1, 1))
                .block((THREADS, 1, 1))
                .shared_mem_bytes(THREADS * 4)
                .stream(&stream)
                .arg(&p_out)
                .arg(&blk)
                .launch()
                .expect("launch");
        }
        stream.synchronize().expect("sync");
        let mut got = vec![0u8; n];
        d_out.copy_to_host(&mut got).expect("download");
        assert_eq!(dec(&got), spec(), "device != spec");
    }
}
