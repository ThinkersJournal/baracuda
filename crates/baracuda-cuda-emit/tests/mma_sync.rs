// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::Mma` over the dense `mma.sync` atoms: the emitted register lists, and the declines.
//! The device half (`--features device-tests`) runs every lowered atom and compares it with the oracle.

use baracuda_cuda_emit::Cuda;
use unpopped::backend::{Backend, LowerError};
use unpopped::exec::{AllocDecl, Extent, LaunchShape, MemorySpace};
use unpopped::kernel::{Block, KernelFn, Stmt, check_kernel};
use unpopped::mma::MmaAtom;
use unpopped_vocab::ElementKind;

/// A warp that runs `atom` once over its (unfilled) `Private` fragments.
fn kernel(atom: MmaAtom) -> KernelFn {
    let (ta, tb, tacc) = atom.dtypes();
    let allocs = [("a", ta, 0), ("b", tb, 1), ("c", tacc, 2), ("d", tacc, 2)]
        .map(|(name, elem, which)| {
            AllocDecl::new(
                name,
                MemorySpace::Private,
                elem,
                Extent::Static(atom.values(which)),
            )
        })
        .to_vec();
    KernelFn::new(
        "m",
        ElementKind::F32,
        Vec::new(),
        Vec::new(),
        Block(vec![Stmt::Mma {
            atom,
            a: 0,
            b: 1,
            c: 2,
            d: 3,
            extra: Vec::new(),
        }]),
    )
    .with_allocs(allocs)
    .with_launch(LaunchShape::new([32, 1, 1], [1, 1, 1]).with_subgroup(32, 32))
}

fn lowered() -> [(MmaAtom, &'static str, usize, usize); 6] {
    [
        (
            MmaAtom::nvidia_m16n8k16_f16_f32(),
            "m16n8k16.row.col.f32.f16.f16.f32",
            4,
            2,
        ),
        (
            MmaAtom::nvidia_m16n8k16_bf16_f32(),
            "m16n8k16.row.col.f32.bf16.bf16.f32",
            4,
            2,
        ),
        (
            MmaAtom::nvidia_m16n8k8_f16_f32(),
            "m16n8k8.row.col.f32.f16.f16.f32",
            2,
            1,
        ),
        (
            MmaAtom::nvidia_m16n8k8_bf16_f32(),
            "m16n8k8.row.col.f32.bf16.bf16.f32",
            2,
            1,
        ),
        (
            MmaAtom::nvidia_m16n8k8_tf32_f32(),
            "m16n8k8.row.col.f32.tf32.tf32.f32",
            4,
            2,
        ),
        (
            MmaAtom::nvidia_m16n8k4_tf32_f32(),
            "m16n8k4.row.col.f32.tf32.tf32.f32",
            2,
            1,
        ),
    ]
}

/// `{%4, %5}` for two registers from `first`.
fn operand(first: usize, n: usize) -> String {
    let list: Vec<String> = (first..first + n).map(|i| format!("%{i}")).collect();
    format!("{{{}}}", list.join(", "))
}

#[test]
fn each_dense_atom_lowers_to_its_instruction_and_register_lists() {
    for (atom, spelling, na, nb) in lowered() {
        let k = kernel(atom);
        check_kernel(&k).expect("the fixture is well-formed");
        let g = Cuda.lower_kernel(&k).expect("a dense atom lowers");
        let want = format!(
            "mma.sync.aligned.{spelling} {}, {}, {}, {};",
            operand(0, 4),
            operand(4, na),
            operand(4 + na, nb),
            operand(4 + na + nb, 4)
        );
        assert!(g.source.contains(&want), "missing `{want}`:\n{}", g.source);
        assert!(g.source.contains("\"mma.sync needs sm_80 or newer\""));
        assert_eq!(
            g.source.matches("cvt.rna.tf32.f32").count(),
            if spelling.contains("tf32") {
                na + nb
            } else {
                0
            },
            "{spelling}"
        );
    }
}

#[test]
fn a_sixteen_bit_pair_is_packed_low_element_first() {
    let g = Cuda
        .lower_kernel(&kernel(MmaAtom::nvidia_m16n8k16_f16_f32()))
        .expect("lowers");
    for want in [
        "#include <cuda_fp16.h>",
        "__half pv0[8];",
        "unsigned int ra1 = (unsigned int)__half_as_ushort(pv0[2]) | ((unsigned int)__half_as_ushort(pv0[3]) << 16);",
        "unsigned int rb1 = (unsigned int)__half_as_ushort(pv1[2]) | ((unsigned int)__half_as_ushort(pv1[3]) << 16);",
        "pv3[3] = rd3;",
    ] {
        assert!(g.source.contains(want), "missing `{want}`:\n{}", g.source);
    }
}

#[test]
fn every_other_atom_is_declined_by_name() {
    for atom in [
        MmaAtom::nvidia_m16n8k32_s8_s32(),
        MmaAtom::nvidia_m16n8k8_f64_f64(),
        MmaAtom::nvidia_m8n8k4_f64_f64(),
    ] {
        let name = atom.name().to_string();
        match Cuda.lower_kernel(&kernel(atom)) {
            Err(LowerError::UnsupportedKernel { detail }) => {
                assert!(
                    detail.contains(&name) || detail.contains("has no CUDA spelling"),
                    "{detail}"
                );
            }
            other => panic!("expected a decline for {name}, got {other:?}"),
        }
    }
}

/// Each lane loads its fragments from global buffers, runs the atom, and stores its `D` fragment. The device result of
/// every lowered atom must equal the oracle's, which works from the atom's layouts: a register list in the wrong
/// order, or a pair packed the wrong way round, moves values to other places.
#[cfg(all(feature = "nvrtc", feature = "device-tests"))]
mod device {
    use super::*;
    use baracuda_cuda_emit::NvrtcCompiler;
    use baracuda_driver::{Context, Device, DeviceBuffer, Module, Stream, init};
    use unpopped::exec::ExecId;
    use unpopped::ir::ScalarExpr;
    use unpopped::jit::Compiler;
    use unpopped::kernel::{BufferRole, LocalDecl, Param, Place};
    use unpopped::oracle::TypedBuffer;
    use unpopped::oracle::kernel_eval::KernelArg;
    use unpopped::oracle::kernel_launch::run_launch_with_subgroup;
    use unpopped_vocab::TargetId;

    const LANES: u32 = 32;

    /// `k(a, b, c, d)`: rank-1 buffers holding each operand as `lane * values + value`.
    fn loaded(atom: MmaAtom) -> KernelFn {
        let (ta, tb, tacc) = atom.dtypes();
        let types = [ta, tb, tacc, tacc];
        let values = [0, 1, 2, 2].map(|w| atom.values(w));
        let params = ["a", "b", "c", "d"]
            .iter()
            .enumerate()
            .map(|(i, n)| {
                let role = if i == 3 {
                    BufferRole::Write
                } else {
                    BufferRole::Read
                };
                Param::buffer(*n, types[i], role, Some(1))
            })
            .collect();
        let allocs = (0..4)
            .map(|i| {
                AllocDecl::new(
                    ["fa", "fb", "fc", "fd"][i],
                    MemorySpace::Private,
                    types[i],
                    Extent::Static(values[i]),
                )
            })
            .collect();
        let mut locals = Vec::new();
        let mut body = Vec::new();
        // Move one element between `buffer[lane * values + v]` and `alloc[v]` through a fresh local.
        let mut mv = |body: &mut Vec<Stmt>, i: usize, v: u32| {
            let local = locals.len() as u32;
            locals.push(LocalDecl::scalar(types[i]));
            let u32c = |x: u32| Box::new(ScalarExpr::ConstInt(i128::from(x), ElementKind::U32));
            let global = Place::Logical {
                buffer: i as u32,
                coords: vec![ScalarExpr::Add(
                    Box::new(ScalarExpr::Mul(
                        Box::new(ScalarExpr::Exec(ExecId::ThreadIdx(0))),
                        u32c(values[i]),
                    )),
                    u32c(v),
                )],
            };
            let private = Place::Alloc {
                alloc: i as u32,
                index: *u32c(v),
            };
            let (from, to) = if i == 3 {
                (private, global)
            } else {
                (global, private)
            };
            body.push(Stmt::Load { local, place: from });
            body.push(Stmt::Store {
                place: to,
                value: ScalarExpr::Local(local),
            });
        };
        for (i, n) in values.into_iter().enumerate().take(3) {
            for v in 0..n {
                mv(&mut body, i, v);
            }
        }
        body.push(Stmt::Mma {
            atom,
            a: 0,
            b: 1,
            c: 2,
            d: 3,
            extra: Vec::new(),
        });
        for v in 0..values[3] {
            mv(&mut body, 3, v);
        }
        KernelFn::new("m", ElementKind::F32, params, locals, Block(body))
            .with_allocs(allocs)
            .with_launch(LaunchShape::new([LANES, 1, 1], [1, 1, 1]).with_subgroup(LANES, LANES))
    }

    /// Small integers, different from place to place, so every partial sum is exact. With `tf32`, every third one
    /// is `+-(1 + 2^-11)`, halfway between two tf32 values: an operand that was not rounded changes the result.
    fn bytes(t: ElementKind, n: u32, seed: u32, tf32: bool) -> Vec<u8> {
        (0..n)
            .flat_map(|i| {
                let h = (i + seed).wrapping_mul(2_654_435_761) >> 13;
                let mut x = (h % 9) as f32 - 4.0;
                if tf32 && i % 3 == 0 {
                    x = (1.0 + 1.0 / 2048.0) * if h.is_multiple_of(2) { 1.0 } else { -1.0 };
                }
                let bits = x.to_bits();
                match t {
                    ElementKind::F32 => bits.to_le_bytes().to_vec(),
                    ElementKind::Bf16 => ((bits >> 16) as u16).to_le_bytes().to_vec(),
                    ElementKind::F16 => {
                        let half = if x == 0.0 {
                            0
                        } else {
                            let exp = ((bits >> 23) & 0xff) - 127 + 15;
                            (((bits >> 31) << 15) | (exp << 10) | ((bits >> 13) & 0x3ff)) as u16
                        };
                        half.to_le_bytes().to_vec()
                    }
                    other => panic!("{other:?}"),
                }
            })
            .collect()
    }

    #[test]
    fn every_lowered_atom_matches_the_oracle_on_the_device() {
        init().expect("driver init");
        let ctx = Context::new(&Device::get(0).expect("device 0")).expect("context");
        let stream = Stream::new(&ctx).expect("stream");
        let cc = NvrtcCompiler::new(TargetId::parse("cuda:sm89").expect("token")).expect("nvrtc");
        let mut checked = 0usize;
        for (atom, spelling, ..) in lowered() {
            let (ta, tb, tacc) = atom.dtypes();
            let tf32 = atom.tf32_inputs();
            let types = [ta, tb, tacc, tacc];
            let n = [0, 1, 2, 2].map(|w| atom.values(w) * LANES);
            let host = [
                bytes(ta, n[0], 1, tf32),
                bytes(tb, n[1], 1000, false),
                bytes(tacc, n[2], 5000, false),
                vec![0; n[3] as usize * 4],
            ];
            let k = loaded(atom);
            check_kernel(&k).expect("well-formed");
            let mut args: Vec<KernelArg> = (0..4)
                .map(|i| {
                    KernelArg::Buffer(TypedBuffer::new(
                        types[i],
                        vec![i64::from(n[i])],
                        vec![1],
                        host[i].clone(),
                    ))
                })
                .collect();
            run_launch_with_subgroup(&k, &mut args, Some(LANES)).expect("oracle");
            let KernelArg::Buffer(want) = &args[3] else {
                panic!("a buffer")
            };

            let l = Cuda.lower_kernel(&k).expect("lowers");
            let ptx = cc
                .compile(&l.source, &l.name, 10_000)
                .unwrap_or_else(|e| panic!("{spelling}: {e}\n{}", l.source));
            let module =
                Module::load_ptx(&ctx, &String::from_utf8(ptx).expect("utf8")).expect("load");
            let func = module.get_function(&l.name).expect("function");
            let dev = host
                .each_ref()
                .map(|h| DeviceBuffer::<u8>::from_slice(&ctx, h).expect("upload"));
            let p = dev.each_ref().map(|d| d.as_raw());
            // `Args_m`: shape, stride and base of each of the four rank-1 buffers.
            let blk: [i64; 12] = std::array::from_fn(|i| match i % 3 {
                0 => i64::from(n[i / 3]),
                1 => 1,
                _ => 0,
            });
            // SAFETY: the kernel is `(const A* p0, const B* p1, const float* p2, float* p3, Args_m a)` with `Args_m` =
            // 12 x i64 (pinned by the source's static_assert); each buffer holds its `n[i]` elements and outlives the
            // launch (synchronised below).
            unsafe {
                func.launch()
                    .grid((1, 1, 1))
                    .block((LANES, 1, 1))
                    .stream(&stream)
                    .arg(&p[0])
                    .arg(&p[1])
                    .arg(&p[2])
                    .arg(&p[3])
                    .arg(&blk)
                    .launch()
                    .expect("launch");
            }
            stream.synchronize().expect("sync");
            let mut got = vec![0u8; host[3].len()];
            dev[3].copy_to_host(&mut got).expect("download");
            let floats = |b: &[u8]| -> Vec<f32> {
                b.chunks(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect()
            };
            let (got, want) = (floats(&got), floats(&want.bytes));
            assert_eq!(got.len(), want.len(), "{spelling}");
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!(g == w, "{spelling} element {i}: device {g} != oracle {w}");
            }
            checked += got.len();
        }
        eprintln!("mma.sync atoms: {checked} D elements compared");
        assert_eq!(checked, 4 * 128 + 2 * 128);
    }
}
