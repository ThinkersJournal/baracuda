// SPDX-License-Identifier: MIT OR Apache-2.0
//! Device proof for the `cp.async` lowering of `Stmt::CopyAsync` (ROADMAP SA-52, Unpopped survey CUDA row 46):
//! every byte width, `.cg`, the L2 prefetch sizes and the `src-size` zero fill, run on the GPU.
#![cfg(all(feature = "nvrtc", feature = "device-tests"))]

use baracuda_cuda_emit::{Cuda, NvrtcCompiler};
use baracuda_driver::{Context, Device, DeviceBuffer, Module, Stream, init};
use unpopped::backend::Backend;
use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace};
use unpopped::ir::ScalarExpr;
use unpopped::jit::Compiler;
use unpopped::kernel::{
    Block, BufferRole, CacheHint, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel,
};
use unpopped_vocab::{ElementKind, TargetId};

const LANES: u32 = 32;

fn int(x: i128) -> ScalarExpr {
    ScalarExpr::ConstInt(x, ElementKind::I32)
}

/// Lane `t` fills its `elems` shared slots with -1, copies `in[t * elems + skew ..]` over them with `cp.async`, and
/// writes the slots to `out[t * elems ..]`.
fn copy_kernel(
    elems: u32,
    valid: Option<u32>,
    cache: CacheHint,
    l2: Option<u32>,
    skew: u32,
) -> KernelFn {
    let lane = |v: u32| {
        ScalarExpr::Add(
            Box::new(ScalarExpr::Mul(
                Box::new(ScalarExpr::Exec(ExecId::ThreadIdx(0))),
                Box::new(ScalarExpr::ConstInt(elems.into(), ElementKind::U32)),
            )),
            Box::new(ScalarExpr::ConstInt(v.into(), ElementKind::U32)),
        )
    };
    let shared = |v| Place::Alloc {
        alloc: 0,
        index: lane(v),
    };
    let mut body: Vec<Stmt> = (0..elems)
        .map(|v| Stmt::Store {
            place: shared(v),
            value: ScalarExpr::Const(-1.0),
        })
        .collect();
    body.push(Stmt::CopyAsync {
        dst: shared(0),
        src: Place::Logical {
            buffer: 0,
            coords: vec![lane(skew)],
        },
        elems,
        valid: valid.map(|v| int(v.into())),
        cache,
        l2_prefetch: l2,
    });
    body.push(Stmt::AsyncCommit);
    body.push(Stmt::AsyncWait { pending: 0 });
    for v in 0..elems {
        body.push(Stmt::Load {
            local: v,
            place: shared(v),
        });
        body.push(Stmt::Store {
            place: Place::Logical {
                buffer: 1,
                coords: vec![lane(v)],
            },
            value: ScalarExpr::Local(v),
        });
    }
    let f32k = ElementKind::F32;
    KernelFn::new(
        "cp",
        f32k,
        vec![
            Param::buffer("src", f32k, BufferRole::Read, Some(1)),
            Param::buffer("dst", f32k, BufferRole::Write, Some(1)),
        ],
        (0..elems).map(|_| LocalDecl::scalar(f32k)).collect(),
        Block(body),
    )
    .with_allocs(vec![AllocDecl::new(
        "s",
        MemorySpace::Shared,
        f32k,
        Extent::Static(LANES * elems),
    )])
    .with_launch(LaunchShape::new([LANES, 1, 1], [1, 1, 1]))
}

#[test]
fn cp_async_copies_and_zero_fills_on_the_device() {
    use CacheHint::{Auto, Global};
    init().expect("driver init");
    let ctx = Context::new(&Device::get(0).expect("device 0")).expect("context");
    let stream = Stream::new(&ctx).expect("stream");
    let cc = NvrtcCompiler::new(TargetId::parse("cuda:sm89").expect("token")).expect("nvrtc");

    // (elements, valid, cache, L2 prefetch, source skew)
    let mut cases = vec![
        (1, None, Auto, None, 0),
        (2, None, Auto, None, 0),
        (4, None, Auto, None, 0),
        (4, None, Global, None, 0),
        (4, None, Auto, Some(64), 0),
        (4, None, Auto, Some(128), 0),
        (4, None, Global, Some(256), 0),
    ];
    for elems in [1, 2, 4] {
        for valid in 0..=elems {
            cases.push((elems, Some(valid), Auto, None, 0));
        }
    }
    // `valid` 0 reads nothing: a source far out of range must neither trap nor fault.
    cases.push((4, Some(0), Auto, None, 1 << 20));

    for (elems, valid, cache, l2, skew) in cases {
        let what = format!("elems {elems} valid {valid:?} {cache:?} L2 {l2:?} skew {skew}");
        let k = copy_kernel(elems, valid, cache, l2, skew);
        check_kernel(&k).unwrap_or_else(|e| panic!("{what}: {e:?}"));
        let l = Cuda.lower_kernel(&k).expect("lowers");
        let ptx = cc
            .compile(&l.source, &l.name, 10_000)
            .unwrap_or_else(|e| panic!("{what}: {e}\n{}", l.source));
        let module = Module::load_ptx(&ctx, &String::from_utf8(ptx).expect("utf8")).expect("load");
        let func = module.get_function(&l.name).expect("function");

        let n = LANES * elems;
        let src: Vec<f32> = (0..n).map(|i| 100.0 + i as f32).collect();
        let dsrc = DeviceBuffer::<f32>::from_slice(&ctx, &src).expect("upload");
        let ddst = DeviceBuffer::<f32>::from_slice(&ctx, &vec![-2.0; n as usize]).expect("upload");
        // `Args_cp`: shape, stride and base of each rank-1 buffer.
        let blk: [i64; 6] = [n.into(), 1, 0, n.into(), 1, 0];
        let (ps, pd) = (dsrc.as_raw(), ddst.as_raw());
        // SAFETY: the kernel takes the two buffer pointers and then `Args_cp` (pinned by its static_assert);
        // both buffers hold `n` elements and outlive the launch (synchronised below).
        unsafe {
            func.launch()
                .grid((1, 1, 1))
                .block((LANES, 1, 1))
                .stream(&stream)
                .arg(&ps)
                .arg(&pd)
                .arg(&blk)
                .launch()
        }
        .expect("launch");
        stream
            .synchronize()
            .unwrap_or_else(|e| panic!("{what}: {e}\n{}", l.source));
        let mut got = vec![0.0f32; n as usize];
        ddst.copy_to_host(&mut got).expect("download");

        let want: Vec<f32> = (0..n)
            .map(|i| match valid {
                Some(v) if i % elems >= v => 0.0,
                _ => src[i as usize],
            })
            .collect();
        assert_eq!(got, want, "{what}\n{}", l.source);
    }
}
