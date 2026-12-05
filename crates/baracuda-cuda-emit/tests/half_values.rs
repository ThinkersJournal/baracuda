// SPDX-License-Identifier: MIT OR Apache-2.0
//! 16-bit float VALUES in the kernel layer: `F16` / `Bf16` buffers and locals are loaded, held and stored; arithmetic is declined by
//! name, and a collective on one is refused by unpopped's checker (pinned here, so the day it is admitted this test says so). The device
//! test compares bit patterns with unpopped's oracle.

use baracuda_cuda_emit::Cuda;
use unpopped::backend::Backend;
use unpopped::exec::{ExecId, LaunchShape, Scope};
use unpopped::ir::{ReduceOp, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, CollectiveKind, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel,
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
fn half_arithmetic_is_declined_and_a_half_collective_is_refused_by_the_checker() {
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
        let d = format!("{:?}", Cuda.lower_kernel(&add).expect_err("a half Add"));
        assert!(d.contains("moved, not computed"), "{d}");

        let max = kernel(
            t,
            vec![Stmt::Collective {
                kind: CollectiveKind::Reduce(ReduceOp::Max),
                value: ScalarExpr::Local(0),
                result: 1,
                scope: Scope::Subgroup,
            }],
            ScalarExpr::Local(1),
        );
        let d = format!("{:?}", check_kernel(&max).expect_err("the checker"));
        assert!(d.contains("CollectiveUnsupported"), "{d}");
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

    #[test]
    fn half_copies_keep_every_bit_on_the_device() {
        init().expect("driver init");
        let ctx = Context::new(&Device::get(0).expect("device 0")).expect("context");
        let stream = Stream::new(&ctx).expect("stream");
        let cc = NvrtcCompiler::new(TargetId::parse("cuda:sm89").expect("token")).expect("nvrtc");
        let mut checked = 0usize;
        for t in HALVES {
            let bytes: Vec<u8> = data(t).iter().flat_map(|w| w.to_le_bytes()).collect();
            {
                let k = copy(t);
                let n = THREADS as i64;
                let mut args = vec![
                    KernelArg::Buffer(TypedBuffer::new(t, vec![n], vec![1], bytes.clone())),
                    KernelArg::Buffer(TypedBuffer::new(t, vec![n], vec![1], vec![0; bytes.len()])),
                ];
                run_launch_with_subgroup(&k, &mut args, Some(32)).expect("oracle");
                let want = match &args[1] {
                    KernelArg::Buffer(b) => words(&b.bytes),
                    other => panic!("{other:?}"),
                };
                let g = Cuda.lower_kernel(&k).expect("lowers");
                let ptx = cc
                    .compile(&g.source, &g.name, 10_000)
                    .unwrap_or_else(|e| panic!("{t:?}: {e}\n{}", g.source));
                let module =
                    Module::load_ptx(&ctx, &String::from_utf8(ptx).expect("utf8")).expect("load");
                let func = module.get_function(&g.name).expect("function");
                let d_in = DeviceBuffer::<u8>::from_slice(&ctx, &bytes).expect("upload");
                let d_out = DeviceBuffer::<u8>::zeros(&ctx, bytes.len()).expect("alloc");
                let (p_in, p_out) = (d_in.as_raw(), d_out.as_raw());
                let blk: [i64; 6] = [n, 1, 0, n, 1, 0];
                // SAFETY: the kernel is `(T* p0, T* p1, Args_half a)` with `Args_half` = 6 x i64 (two rank-1 buffers, pinned by the
                // source's static_assert); both buffers hold `THREADS` halves and outlive the launch (synchronised below).
                unsafe {
                    func.launch()
                        .grid((1, 1, 1))
                        .block((THREADS as u32, 1, 1))
                        .stream(&stream)
                        .arg(&p_in)
                        .arg(&p_out)
                        .arg(&blk)
                        .launch()
                        .expect("launch");
                }
                stream.synchronize().expect("sync");
                let mut got = vec![0u8; bytes.len()];
                d_out.copy_to_host(&mut got).expect("download");
                for (lane, (g, w)) in words(&got).into_iter().zip(want).enumerate() {
                    assert!(
                        g == w,
                        "{t:?} lane {lane}: device {g:#06x} != oracle {w:#06x}"
                    );
                    checked += 1;
                }
            }
        }
        eprintln!("half copies: {checked} lane results compared");
        assert_eq!(checked, 2 * THREADS);
    }
}
