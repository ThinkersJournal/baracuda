// SPDX-License-Identifier: MIT OR Apache-2.0
//! 16-bit float VALUES in the kernel layer: `F16` / `Bf16` buffers and locals are loaded, held and stored; arithmetic is declined by
//! name, and the collectives unpopped's checker admits on one (shuffle, broadcast, reduce, scan) are lowered. The device tests compare
//! with unpopped's oracle.

use baracuda_cuda_emit::Cuda;
use unpopped::backend::Backend;
use unpopped::exec::{ExecId, LaunchShape, Scope};
use unpopped::ir::{ReduceOp, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, CollectiveKind, KernelFn, LocalDecl, Param, Place, ShuffleMode, Stmt,
    VoteKind, check_kernel,
};
use unpopped_vocab::ElementKind;

const THREADS: usize = 64;
const HALVES: [ElementKind; 2] = [ElementKind::F16, ElementKind::Bf16];

fn at() -> Vec<ScalarExpr> {
    vec![ScalarExpr::Exec(ExecId::ThreadIdx(0))]
}

/// `out[i] = value` after `l0 = inp[i]`, in an `F32`-compute kernel; `extra` runs between.
fn kernel(t: ElementKind, extra: Vec<Stmt>, value: ScalarExpr) -> KernelFn {
    let mut body = vec![Stmt::Load {
        local: 0,
        place: Place::Logical {
            buffer: 0,
            coords: at(),
        },
    }];
    body.extend(extra);
    body.push(Stmt::Store {
        place: Place::Logical {
            buffer: 1,
            coords: at(),
        },
        value,
    });
    KernelFn::new(
        "half",
        ElementKind::F32,
        vec![
            Param::buffer("inp", t, BufferRole::Read, Some(1)),
            Param::buffer("out", t, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::scalar(t), LocalDecl::scalar(t)],
        Block(body),
    )
    .with_launch(LaunchShape::new([THREADS as u32, 1, 1], [1, 1, 1]))
}

/// `out[i] = collective(inp[i])` over each warp.
fn collective(t: ElementKind, kind: CollectiveKind) -> KernelFn {
    kernel(
        t,
        vec![Stmt::Collective {
            kind,
            value: ScalarExpr::Local(0),
            result: 1,
            scope: Scope::Subgroup,
        }],
        ScalarExpr::Local(1),
    )
}

const OPS: [ReduceOp; 4] = [ReduceOp::Sum, ReduceOp::Prod, ReduceOp::Max, ReduceOp::Min];

/// The folds: a reduce, an inclusive and an exclusive scan.
fn folds(op: ReduceOp) -> [CollectiveKind; 3] {
    [
        CollectiveKind::Reduce(op),
        CollectiveKind::Scan {
            op,
            exclusive: false,
        },
        CollectiveKind::Scan {
            op,
            exclusive: true,
        },
    ]
}

/// The lane movers.
fn moves() -> Vec<CollectiveKind> {
    let u = |v| ScalarExpr::ConstInt(v, ElementKind::U32);
    let mut out: Vec<CollectiveKind> = [
        (ShuffleMode::Idx, 5),
        (ShuffleMode::Up, 3),
        (ShuffleMode::Down, 3),
        (ShuffleMode::Xor, 9),
    ]
    .into_iter()
    .map(|(mode, v)| CollectiveKind::Shuffle {
        mode,
        operand: u(v),
    })
    .collect();
    out.push(CollectiveKind::Broadcast { lane: u(4) });
    out
}

#[test]
fn half_collectives_lower_and_a_half_vote_is_refused_by_the_checker() {
    for t in HALVES {
        for kind in moves().into_iter().chain(OPS.into_iter().flat_map(folds)) {
            let k = collective(t, kind.clone());
            check_kernel(&k).expect("well-formed");
            let s = Cuda.lower_kernel(&k).expect("lowers").source;
            assert!(s.contains("_as_ushort(_v)"), "{kind:?}: {s}");
        }
        let vote = collective(t, CollectiveKind::Vote(VoteKind::Any));
        let d = format!("{:?}", check_kernel(&vote).expect_err("the checker"));
        assert!(d.contains("CollectiveUnsupported"), "{d}");
    }
}

fn copy(t: ElementKind) -> KernelFn {
    kernel(
        t,
        vec![Stmt::Let {
            local: 1,
            init: ScalarExpr::Local(0),
        }],
        ScalarExpr::Local(1),
    )
}

#[test]
fn half_values_are_loaded_held_and_stored() {
    for (t, ctype, header) in [
        (ElementKind::F16, "__half", "#include <cuda_fp16.h>"),
        (ElementKind::Bf16, "__nv_bfloat16", "#include <cuda_bf16.h>"),
    ] {
        let k = copy(t);
        check_kernel(&k).expect("well-formed");
        let s = Cuda.lower_kernel(&k).expect("lowers").source;
        assert!(
            s.contains(header) && s.contains(&format!("const {ctype}* p0")),
            "{s}"
        );
    }
}

#[test]
fn half_add_prints_the_native_operation_and_longer_arithmetic_is_declined() {
    for t in HALVES {
        let add = kernel(
            t,
            vec![],
            ScalarExpr::Add(
                Box::new(ScalarExpr::Local(0)),
                Box::new(ScalarExpr::Local(0)),
            ),
        );
        check_kernel(&add).expect("well-formed");
        let s = Cuda.lower_kernel(&add).expect("a half Add lowers").source;
        assert!(s.contains("__hadd("), "{s}");
        // Division has no native half spelling here: still declined by name.
        let div = kernel(
            t,
            vec![],
            ScalarExpr::Div(
                Box::new(ScalarExpr::Local(0)),
                Box::new(ScalarExpr::Local(0)),
            ),
        );
        check_kernel(&div).expect("well-formed");
        let d = format!("{:?}", Cuda.lower_kernel(&div).expect_err("a half Div"));
        assert!(d.contains("moved, not computed"), "{d}");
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

    /// Every 16-bit pattern class a copy must keep: finite values, both zeros, both infinities and two NaN payloads.
    fn data(t: ElementKind) -> Vec<u16> {
        let (one, nan, inf) = if t == ElementKind::F16 {
            (0x3c00u16, 0x7e01u16, 0x7c00u16)
        } else {
            (0x3f80, 0x7fc1, 0x7f80)
        };
        let mut v: Vec<u16> = (0..THREADS as u16).map(|i| one + i * 37).collect();
        v[..8].copy_from_slice(&[0, 0x8000, inf, inf | 0x8000, nan, nan | 0x8000, 1, 0xffff]);
        v
    }

    fn words(bytes: &[u8]) -> Vec<u16> {
        bytes
            .chunks(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect()
    }

    struct Gpu {
        ctx: Context,
        stream: Stream,
        cc: NvrtcCompiler,
    }

    fn gpu() -> Gpu {
        init().expect("driver init");
        let ctx = Context::new(&Device::get(0).expect("device 0")).expect("context");
        let stream = Stream::new(&ctx).expect("stream");
        let cc = NvrtcCompiler::new(TargetId::parse("cuda:sm89").expect("token")).expect("nvrtc");
        Gpu { ctx, stream, cc }
    }

    /// `(device, oracle)` output of `k` over `input`.
    fn run(g: &Gpu, t: ElementKind, k: &KernelFn, input: &[u16]) -> (Vec<u16>, Vec<u16>) {
        let bytes: Vec<u8> = input.iter().flat_map(|w| w.to_le_bytes()).collect();
        let n = THREADS as i64;
        let mut args = vec![
            KernelArg::Buffer(TypedBuffer::new(t, vec![n], vec![1], bytes.clone())),
            KernelArg::Buffer(TypedBuffer::new(t, vec![n], vec![1], vec![0; bytes.len()])),
        ];
        run_launch_with_subgroup(k, &mut args, Some(32)).expect("oracle");
        let want = match &args[1] {
            KernelArg::Buffer(b) => words(&b.bytes),
            other => panic!("{other:?}"),
        };
        let l = Cuda.lower_kernel(k).expect("lowers");
        let ptx =
            g.cc.compile(&l.source, &l.name, 10_000)
                .unwrap_or_else(|e| panic!("{t:?}: {e}\n{}", l.source));
        let module =
            Module::load_ptx(&g.ctx, &String::from_utf8(ptx).expect("utf8")).expect("load");
        let func = module.get_function(&l.name).expect("function");
        let d_in = DeviceBuffer::<u8>::from_slice(&g.ctx, &bytes).expect("upload");
        let d_out = DeviceBuffer::<u8>::zeros(&g.ctx, bytes.len()).expect("alloc");
        let (p_in, p_out) = (d_in.as_raw(), d_out.as_raw());
        let blk: [i64; 6] = [n, 1, 0, n, 1, 0];
        // SAFETY: the kernel is `(T* p0, T* p1, Args_half a)` with `Args_half` = 6 x i64 (two rank-1 buffers, pinned by the
        // source's static_assert); both buffers hold `THREADS` halves and outlive the launch (synchronised below).
        unsafe {
            func.launch()
                .grid((1, 1, 1))
                .block((THREADS as u32, 1, 1))
                .stream(&g.stream)
                .arg(&p_in)
                .arg(&p_out)
                .arg(&blk)
                .launch()
                .expect("launch");
        }
        g.stream.synchronize().expect("sync");
        let mut got = vec![0u8; bytes.len()];
        d_out.copy_to_host(&mut got).expect("download");
        (words(&got), want)
    }

    fn assert_bits(what: &str, got: &[u16], want: &[u16]) -> usize {
        assert_eq!((got.len(), want.len()), (THREADS, THREADS), "{what}");
        for (lane, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(
                g == w,
                "{what} lane {lane}: device {g:#06x} != oracle {w:#06x}"
            );
        }
        got.len()
    }

    #[test]
    fn half_copies_and_lane_moves_keep_every_bit_on_the_device() {
        let g = gpu();
        let mut checked = 0usize;
        for t in HALVES {
            let (got, want) = run(&g, t, &copy(t), &data(t));
            checked += assert_bits(&format!("{t:?} copy"), &got, &want);
            for kind in moves() {
                let (got, want) = run(&g, t, &collective(t, kind.clone()), &data(t));
                checked += assert_bits(&format!("{t:?} {kind:?}"), &got, &want);
            }
        }
        eprintln!("half copies and lane moves: {checked} lane results compared");
        assert_eq!(checked, 2 * 6 * THREADS);
    }

    /// Equal as values: a NaN equals a NaN (payloads of a fold are not pinned) and `-0` equals `+0`.
    fn same(t: ElementKind, a: u16, b: u16) -> bool {
        let exp = if t == ElementKind::F16 {
            0x7c00
        } else {
            0x7f80
        };
        let nan = |x: u16| x & 0x7fff > exp;
        a == b || (nan(a) && nan(b)) || (a | b) & 0x7fff == 0
    }

    /// Fold inputs whose every partial result is exact (the butterfly and the oracle fold in different orders).
    fn cases(t: ElementKind, op: ReduceOp) -> Vec<(&'static str, Vec<u16>)> {
        // Bit patterns of 0.5, 1, 2, 3, 4, -1, +inf and a NaN.
        let [half, one, two, three, four, neg, inf, nan]: [u16; 8] = if t == ElementKind::F16 {
            [
                0x3800, 0x3c00, 0x4000, 0x4200, 0x4400, 0xbc00, 0x7c00, 0x7e01,
            ]
        } else {
            [
                0x3f00, 0x3f80, 0x4000, 0x4040, 0x4080, 0xbf80, 0x7f80, 0x7fc1,
            ]
        };
        let cycle = |v: &[u16]| (0..THREADS).map(|i| v[i % v.len()]).collect::<Vec<u16>>();
        let plain = match op {
            ReduceOp::Sum => cycle(&[one, two, three, four, neg, half, half]),
            ReduceOp::Prod => cycle(&[two, half, neg, one, two, two, half, half]),
            _ => cycle(&[one, neg, four, half, three, two]),
        };
        let mut with_nan = plain.clone();
        with_nan[3] = nan;
        with_nan[40] = nan;
        let mut with_inf = plain.clone();
        with_inf[5] = inf;
        with_inf[37] = inf;
        vec![
            ("plain", plain),
            ("a NaN", with_nan),
            ("an infinity", with_inf),
        ]
    }

    #[test]
    fn half_folds_match_the_oracle_on_the_device() {
        let g = gpu();
        let mut checked = 0usize;
        for t in HALVES {
            for op in OPS {
                for (name, x) in cases(t, op) {
                    for kind in folds(op) {
                        let (got, want) = run(&g, t, &collective(t, kind.clone()), &x);
                        assert_eq!(got.len(), want.len());
                        for (lane, (d, w)) in got.iter().zip(&want).enumerate() {
                            assert!(
                                same(t, *d, *w),
                                "{t:?} {kind:?} {name} lane {lane}: device {d:#06x} != oracle {w:#06x}"
                            );
                            checked += 1;
                        }
                    }
                }
            }
        }
        eprintln!("half folds: {checked} lane results compared");
        assert_eq!(checked, 2 * 4 * 3 * 3 * THREADS);
    }
}
