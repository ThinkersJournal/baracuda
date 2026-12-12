// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::Mma` over the dense `mma.sync` atoms: the emitted register lists, and the declines.
//! The device half (`--features device-tests`) runs every lowered atom and compares it with the oracle.

use baracuda_cuda_emit::Cuda;
use unpopped::backend::{Backend, LowerError};
use unpopped::exec::{AllocDecl, Extent, LaunchShape, MemorySpace};
use unpopped::kernel::{Block, KernelFn, Stmt, check_kernel};
use unpopped::mma::MmaAtom;
use unpopped_vocab::ElementKind;
use unpopped_vocab::layout_algebra::Layout;

fn flat(modes: &[(i64, i64)]) -> Layout {
    let leaves: Vec<Layout> = modes
        .iter()
        .map(|&(s, d)| Layout::leaf(s, d).expect("a mode"))
        .collect();
    Layout::from_modes(&leaves).expect("a layout")
}

/// `base` made 2:4 sparse with the PTX `A` layout and the metadata layout `meta`.
fn sparse(base: MmaAtom, dtype: ElementKind, meta: &[(i64, i64)]) -> MmaAtom {
    let a = flat(&[(4, 32), (8, 1), (2, 16), (2, 8)]);
    base.with_sparse_24(&a, (dtype, &flat(meta)))
        .expect("a well-formed sparse atom")
}

/// A warp that runs `atom` once over its (unfilled) `Private` fragments.
fn kernel(atom: MmaAtom) -> KernelFn {
    let (ta, tb, tacc) = atom.dtypes();
    let mut allocs = [("a", ta, 0), ("b", tb, 1), ("c", tacc, 2), ("d", tacc, 2)]
        .map(|(name, elem, which)| {
            AllocDecl::new(
                name,
                MemorySpace::Private,
                elem,
                Extent::Static(atom.values(which)),
            )
        })
        .to_vec();
    let extra: Vec<u32> = atom
        .extras()
        .enumerate()
        .map(|(i, (_, elem))| {
            allocs.push(AllocDecl::new(
                "e",
                MemorySpace::Private,
                elem,
                Extent::Static(atom.values(3 + i)),
            ));
            4 + i as u32
        })
        .collect();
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
            extra,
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
fn a_sparse_atom_lowers_to_mma_sp_with_one_metadata_field_per_value() {
    type Ctor = fn(ElementKind) -> Result<MmaAtom, unpopped::mma::MmaAtomError>;
    let atoms: [(Ctor, &str); 2] = [
        (MmaAtom::nvidia_m16n8k16_sparse_f16_f32, "f16"),
        (MmaAtom::nvidia_m16n8k16_sparse_bf16_f32, "bf16"),
    ];
    for (ctor, kind) in atoms {
        for meta in [ElementKind::U32, ElementKind::I32] {
            let k = kernel(ctor(meta).expect("an integer metadata type"));
            check_kernel(&k).expect("the fixture is well-formed");
            let g = Cuda.lower_kernel(&k).expect("a sparse atom lowers");
            let want = format!(
                "mma.sp::ordered_metadata.sync.aligned.m16n8k16.row.col.f32.{kind}.{kind}.f32 {}, {}, {}, {}, %12, 0;",
                operand(0, 4),
                operand(4, 2),
                operand(6, 2),
                operand(8, 4)
            );
            assert!(g.source.contains(&want), "missing `{want}`:\n{}", g.source);
            assert!(g.source.contains("(((unsigned int)pv4[7] & 0xfu) << 28);"));
            assert!(g.source.contains("\"r\"(rm)"));
        }
    }
}

#[test]
fn every_other_atom_is_declined_by_name() {
    for atom in [
        MmaAtom::nvidia_m16n8k32_s8_s32(),
        MmaAtom::nvidia_m16n8k8_f64_f64(),
        MmaAtom::nvidia_m8n8k4_f64_f64(),
        // Sparse, but with the metadata field order within a row reversed: not the PTX layout.
        sparse(
            MmaAtom::nvidia_m16n8k16_f16_f32(),
            ElementKind::U32,
            &[(4, 0), (8, 1), (2, 8), (4, 16)],
        ),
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

    /// `k(a, b, c, d, extras..)`: rank-1 buffers holding each operand as `lane * values + value`.
    fn loaded(atom: MmaAtom) -> KernelFn {
        let (ta, tb, tacc) = atom.dtypes();
        let mut types = vec![ta, tb, tacc, tacc];
        let mut values = [0, 1, 2, 2].map(|w| atom.values(w)).to_vec();
        for (i, (_, ty)) in atom.extras().enumerate() {
            types.push(ty);
            values.push(atom.values(3 + i));
        }
        let count = types.len();
        let params = ["a", "b", "c", "d", "e"][..count]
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
        let allocs = (0..count)
            .map(|i| {
                AllocDecl::new(
                    ["fa", "fb", "fc", "fd", "fe"][i],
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
        for (i, &n) in values.iter().enumerate().filter(|(i, _)| *i != 3) {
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
            extra: (4..count as u32).collect(),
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

    fn floats(b: &[u8]) -> Vec<f32> {
        b.chunks(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    /// Run `k` on one warp over `host` (operand `i` holds `n[i]` elements) and return buffer 3, the `D` fragments.
    fn run(g: &Gpu, k: &KernelFn, host: &[Vec<u8>], n: &[u32]) -> Vec<f32> {
        let l = Cuda.lower_kernel(k).expect("lowers");
        let ptx =
            g.cc.compile(&l.source, &l.name, 10_000)
                .unwrap_or_else(|e| panic!("{e}\n{}", l.source));
        let module =
            Module::load_ptx(&g.ctx, &String::from_utf8(ptx).expect("utf8")).expect("load");
        let func = module.get_function(&l.name).expect("function");
        let dev: Vec<_> = host
            .iter()
            .map(|h| DeviceBuffer::<u8>::from_slice(&g.ctx, h).expect("upload"))
            .collect();
        let p: Vec<_> = dev.iter().map(|d| d.as_raw()).collect();
        // `Args_m`: shape, stride and base of each rank-1 buffer. Unused trailing entries stay zero.
        let mut blk = [0i64; 15];
        for (i, len) in n.iter().enumerate() {
            blk[3 * i] = i64::from(*len);
            blk[3 * i + 1] = 1;
        }
        let mut launch = func
            .launch()
            .grid((1, 1, 1))
            .block((LANES, 1, 1))
            .stream(&g.stream);
        for ptr in &p {
            launch = launch.arg(ptr);
        }
        let (four, five): ([i64; 12], [i64; 15]) = (std::array::from_fn(|i| blk[i]), blk);
        launch = if n.len() == 4 {
            launch.arg(&four)
        } else {
            launch.arg(&five)
        };
        // SAFETY: the kernel takes one pointer per buffer and then `Args_m` = 3 x i64 per buffer (pinned by the
        // source's static_assert), which `four` / `five` are; each buffer holds its `n[i]` elements and outlives the
        // launch (synchronised below).
        unsafe { launch.launch() }.expect("launch");
        g.stream.synchronize().expect("sync");
        let mut got = vec![0u8; host[3].len()];
        dev[3].copy_to_host(&mut got).expect("download");
        floats(&got)
    }

    /// The sparse atoms against the product of the dense matrix their operands describe. The dense `A` (16 x 16,
    /// two non-zeros in every four of a row) is built here first; the compressed operand and the positions are read
    /// out of it, so the expected value never passes through the compressed form.
    #[test]
    fn the_sparse_atoms_match_the_dense_product_on_the_device() {
        const PAIRS: [(u32, u32); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
        let gpu = gpu();
        let mut checked = 0usize;
        for ctor in [
            MmaAtom::nvidia_m16n8k16_sparse_f16_f32,
            MmaAtom::nvidia_m16n8k16_sparse_bf16_f32,
        ] {
            let atom = ctor(ElementKind::U32).expect("an integer metadata type");
            let (t, _, _) = atom.dtypes();
            let mut dense = [0f32; 16 * 16];
            let mut comp = [0f32; 16 * 8];
            let mut positions = [0u32; 16 * 4];
            let mut seen = [false; 6];
            for r in 0..16u32 {
                for chunk in 0..4u32 {
                    let h = (r * 4 + chunk + 7).wrapping_mul(2_654_435_761) >> 13;
                    let which = (h % 6) as usize;
                    seen[which] = true;
                    let (i0, i1) = PAIRS[which];
                    positions[(r + 16 * chunk) as usize] = i0 | (i1 << 2);
                    for (kept, pos) in [i0, i1].into_iter().enumerate() {
                        let x = ((h >> (3 + 4 * kept)) % 4 + 1) as f32
                            * if (h >> kept) & 1 == 0 { 1.0 } else { -1.0 };
                        dense[(r + 16 * (4 * chunk + pos)) as usize] = x;
                        comp[(r + 16 * (2 * chunk + kept as u32)) as usize] = x;
                    }
                }
            }
            assert_eq!(seen, [true; 6], "every pair of positions is exercised");
            let small = |seed: u32, i: u32| {
                (((i + seed).wrapping_mul(2_654_435_761) >> 13) % 9) as f32 - 4.0
            };
            let b: Vec<f32> = (0..16 * 8).map(|i| small(1000, i)).collect();
            let c: Vec<f32> = (0..16 * 8).map(|i| small(5000, i)).collect();
            // Fragment buffer of operand `which`, taking each element from its logical place.
            let frag = |which: usize, from: &dyn Fn(u32) -> f32| -> Vec<f32> {
                (0..LANES)
                    .flat_map(|lane| (0..atom.values(which)).map(move |v| (lane, v)))
                    .map(|(lane, v)| from(atom.id(which, lane, v).expect("in range")))
                    .collect()
            };
            let halves = |v: &[f32]| -> Vec<u8> {
                v.iter()
                    .flat_map(|&x| {
                        let bits = x.to_bits();
                        let half = match t {
                            ElementKind::Bf16 => (bits >> 16) as u16,
                            _ if x == 0.0 => 0,
                            _ => {
                                let exp = ((bits >> 23) & 0xff) - 127 + 15;
                                (((bits >> 31) << 15) | (exp << 10) | ((bits >> 13) & 0x3ff)) as u16
                            }
                        };
                        half.to_le_bytes()
                    })
                    .collect()
            };
            let words = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
            let meta: Vec<u8> = frag(3, &|id| positions[id as usize] as f32)
                .iter()
                .flat_map(|&x| (x as u32).to_le_bytes())
                .collect();
            let fa = halves(&frag(0, &|id| comp[id as usize]));
            let fb = halves(&frag(1, &|id| b[id as usize]));
            let fc = words(&frag(2, &|id| c[id as usize]));
            let d_len = fc.len();
            let host = vec![fa, fb, fc, vec![0; d_len], meta];
            let n = [0, 1, 2, 2, 3].map(|w| atom.values(w) * LANES);
            let want = frag(2, &|id| {
                let (m, col) = (id % 16, id / 16);
                c[id as usize]
                    + (0..16)
                        .map(|k| dense[(m + 16 * k) as usize] * b[(k + 16 * col) as usize])
                        .sum::<f32>()
            });
            let k = loaded(atom.clone());
            check_kernel(&k).expect("well-formed");
            let got = run(&gpu, &k, &host, &n);
            assert_eq!(got.len(), want.len());
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!(g == w, "{t:?} element {i}: device {g} != dense {w}");
            }
            checked += got.len();
        }
        eprintln!("mma.sp atoms: {checked} D elements compared");
        assert_eq!(checked, 2 * 128);
    }

    #[test]
    fn every_lowered_atom_matches_the_oracle_on_the_device() {
        let gpu = gpu();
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

            let (got, want) = (run(&gpu, &k, &host, &n), floats(&want.bytes));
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
