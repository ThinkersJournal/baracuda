// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP S3: `Wgmma` lowered to `wgmma.mma_async.sync.aligned.m64nNk16.f32`, with the 64-bit shared-memory matrix descriptors derived from the
//! allocation and its layout (PTX ISA 9.5 9.7.17.5.1.2.2), and the fence / commit / wait statements around it.
//!
//! RUNTIME UNVERIFIED on hardware (no sm_90 device on the lane's box): what is checked is the emitted text, with the descriptor words recomputed
//! here from the ISA's bit positions, and that NVRTC and `ptxas -arch=sm_90a` accept the source.

use baracuda_cuda_emit::Cuda;
use unpopped::backend::{Backend, LowerError};
use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{
    BarrierKind, Block, BufferRole, KernelFn, LocalDecl, Major, OperandLayout, Param, Place, Stmt,
    Swizzle, check_kernel,
};
use unpopped_vocab::ElementKind;

const LBO: u32 = 128;
const SBO: u32 = 256;

fn u(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(v.into(), ElementKind::U32)
}
fn alloc(a: u32) -> Place {
    Place::Alloc {
        alloc: a,
        index: u(0),
    }
}
fn canonical(major: Major) -> OperandLayout {
    OperandLayout::Canonical {
        major,
        swizzle: Swizzle::None,
        lbo: Some(LBO),
        sbo: SBO,
    }
}

#[derive(Clone, Copy)]
struct Shape {
    n: u32,
    ab: ElementKind,
    a_layout: OperandLayout,
    b_layout: OperandLayout,
    pending: u32,
}

fn plain(n: u32) -> Shape {
    Shape {
        n,
        ab: ElementKind::Bf16,
        a_layout: canonical(Major::K),
        b_layout: canonical(Major::K),
        pending: 0,
    }
}

/// Allocations: 0 `A` and 1 `B` (`Shared`), 2 the `D` fragment (`Private`). One warpgroup.
fn kernel(s: Shape) -> KernelFn {
    KernelFn::new(
        "wg",
        ElementKind::F32,
        vec![Param::buffer(
            "out",
            ElementKind::F32,
            BufferRole::Write,
            Some(1),
        )],
        vec![LocalDecl::scalar(ElementKind::F32)],
        Block(vec![
            Stmt::ProxyFence {
                space: MemorySpace::Shared,
            },
            Stmt::Barrier {
                scope: Scope::Block,
                kind: BarrierKind::Full,
            },
            Stmt::WgmmaFence,
            Stmt::Wgmma {
                n: s.n,
                ab: s.ab,
                acc: ElementKind::F32,
                a: alloc(0),
                b: alloc(1),
                d: 2,
                scale_d: u(0),
                a_layout: s.a_layout,
                b_layout: s.b_layout,
                a_regs: None,
                b_ty: None,
                satfinite: false,
            },
            Stmt::WgmmaCommit,
            Stmt::WgmmaWait { pending: s.pending },
            Stmt::If {
                cond: ScalarExpr::Binary(
                    BinaryOp::CmpEq,
                    Box::new(ScalarExpr::Exec(ExecId::ThreadIdx(0))),
                    Box::new(u(0)),
                ),
                then: Block(vec![
                    Stmt::Load {
                        local: 0,
                        place: alloc(2),
                    },
                    Stmt::Store {
                        place: Place::Logical {
                            buffer: 0,
                            coords: vec![u(0)],
                        },
                        value: ScalarExpr::Local(0),
                    },
                ]),
                els: Block(vec![]),
            },
        ]),
    )
    .with_allocs(vec![
        AllocDecl::new("a", MemorySpace::Shared, s.ab, Extent::Static(64 * 16)),
        AllocDecl::new("b", MemorySpace::Shared, s.ab, Extent::Static(s.n * 16)),
        AllocDecl::new(
            "d",
            MemorySpace::Private,
            ElementKind::F32,
            Extent::Static(s.n / 2),
        ),
    ])
    .with_launch(LaunchShape::new([128, 1, 1], [1, 1, 1]).with_subgroup(32, 32))
}

fn refused(s: Shape) -> String {
    match Cuda.lower_kernel(&kernel(s)) {
        Err(LowerError::UnsupportedKernel { detail }) => detail,
        Err(other) => panic!("untyped refusal: {other:?}"),
        Ok(g) => panic!("must be refused, got:\n{}", g.source),
    }
}

/// The constant part of a descriptor (everything but the address): LBO >> 4 at bit 16, SBO >> 4 at bit 32.
fn desc_hi() -> u64 {
    (u64::from(LBO >> 4) << 16) | (u64::from(SBO >> 4) << 32)
}

#[test]
fn wgmma_lowers_with_derived_descriptors_and_a_register_barrier_after_the_wait() {
    for (n, bf16, a_mn, b_mn) in [
        (8u32, true, false, false),
        (64, true, false, false),
        (256, false, true, false),
        (32, false, false, true),
    ] {
        let mut s = plain(n);
        s.ab = if bf16 {
            ElementKind::Bf16
        } else {
            ElementKind::F16
        };
        s.a_layout = canonical(if a_mn { Major::MN } else { Major::K });
        s.b_layout = canonical(if b_mn { Major::MN } else { Major::K });
        let k = kernel(s);
        check_kernel(&k).expect("well-formed");
        let g = Cuda.lower_kernel(&k).expect("lowers");
        let src = &g.source;
        let ty = if bf16 { "bf16" } else { "f16" };
        for want in [
            format!("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.{ty}.{ty} {{%0, "),
            format!(", p, 1, 1, {}, {}; }}", u32::from(a_mn), u32::from(b_mn)),
            format!("| {}ull;", desc_hi()),
            "wgmma.fence.sync.aligned;".to_string(),
            "wgmma.commit_group.sync.aligned;".to_string(),
            "wgmma.wait_group.sync.aligned 0;".to_string(),
            "#error \"wgmma needs sm_90a\"".to_string(),
        ] {
            assert!(src.contains(&want), "n={n}: missing `{want}`:\n{src}");
        }
        // Every `D` register is pinned after the wait, and the operand count is n / 2.
        assert_eq!(
            src.matches("asm volatile(\"\" : \"+f\"(pv2[").count(),
            (n / 2) as usize
        );
        assert_eq!(src.matches("\"+f\"(pv2[").count(), n as usize);
        let wait = src.find("wgmma.wait_group").expect("wait");
        let pin = src.find("asm volatile(\"\" : \"+f\"").expect("pin");
        assert!(wait < pin, "the register barrier follows the wait:\n{src}");
        assert!(
            !src.contains("register barrier"),
            "placeholder left:\n{src}"
        );
    }
}

#[test]
fn what_is_not_built_is_refused_by_name() {
    let mut s = plain(64);
    s.a_layout = OperandLayout::RowMajor;
    let d = refused(s);
    assert!(d.contains("Wgmma") || d.contains("ill-formed"), "{d}");

    let mut s = plain(64);
    s.b_layout = OperandLayout::Canonical {
        major: Major::K,
        swizzle: Swizzle::B128,
        lbo: None,
        sbo: SBO,
    };
    let d = refused(s);
    assert!(d.contains("Wgmma") || d.contains("ill-formed"), "{d}");

    let mut s = plain(64);
    s.pending = 8;
    let d = refused(s);
    assert!(d.contains("WgmmaWait") || d.contains("ill-formed"), "{d}");
}

#[cfg(all(feature = "nvrtc", feature = "device-tests"))]
mod nvrtc {
    use super::*;
    use baracuda_cuda_emit::NvrtcCompiler;
    use baracuda_driver::require_optional;
    use unpopped::jit::Compiler;
    use unpopped_vocab::TargetId;

    fn ptxas() -> Option<std::path::PathBuf> {
        let exe = if cfg!(windows) { "ptxas.exe" } else { "ptxas" };
        let mut cands: Vec<std::path::PathBuf> = Vec::new();
        if let Some(p) = std::env::var_os("CUDA_PATH") {
            cands.push(std::path::PathBuf::from(p).join("bin").join(exe));
        }
        if let Some(path) = std::env::var_os("PATH") {
            cands.extend(std::env::split_paths(&path).map(|d| d.join(exe)));
        }
        cands.into_iter().find(|c| c.is_file())
    }

    fn assemble(exe: &std::path::Path, ptx: &[u8], n: u32) -> std::process::Output {
        let dir = std::env::temp_dir().join(format!("baracuda-wg-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let (src, out) = (dir.join("k.ptx"), dir.join("k.cubin"));
        std::fs::write(&src, ptx).expect("write ptx");
        let r = std::process::Command::new(exe)
            .args(["-arch=sm_90a", "-o"])
            .arg(&out)
            .arg(&src)
            .output()
            .expect("ptxas runs");
        let _ = std::fs::remove_dir_all(&dir);
        r
    }

    /// The kernels are accepted by NVRTC and `ptxas -arch=sm_90a`. Nothing runs.
    #[test]
    fn the_wgmma_kernels_are_accepted_by_nvrtc_and_ptxas_for_sm_90a() {
        let exe = require_optional!(ptxas(), "ptxas from the CUDA toolkit (CUDA_PATH or PATH)");
        let c = NvrtcCompiler::new(TargetId::parse("cuda:sm90a").expect("token"))
            .expect("nvrtc target sm_90a");
        for (n, ab, major) in [
            (8u32, ElementKind::Bf16, Major::K),
            (64, ElementKind::F16, Major::MN),
            (256, ElementKind::Bf16, Major::K),
        ] {
            let mut s = plain(n);
            s.ab = ab;
            s.a_layout = canonical(major);
            let g = Cuda.lower_kernel(&kernel(s)).expect("lowers");
            // Control: the same kernel with a shape that does not exist must be refused, so an acceptance below says something.
            let bad = g.source.replace("k16.f32.", "k17.f32.");
            assert_ne!(bad, g.source);
            let refused = c
                .compile(&bad, &g.name, 10_000)
                .map_or(true, |ptx| !assemble(&exe, &ptx, n).status.success());
            assert!(refused, "n={n}: a `k17` shape was accepted");
            let ptx = c
                .compile(&g.source, &g.name, 10_000)
                .unwrap_or_else(|e| panic!("nvrtc sm_90a n={n}: {e}\n{}", g.source));
            let r = assemble(&exe, &ptx, n);
            assert!(
                r.status.success(),
                "ptxas -arch=sm_90a refused n={n}:\nstdout: {}\nstderr: {}\n{}",
                String::from_utf8_lossy(&r.stdout),
                String::from_utf8_lossy(&r.stderr),
                g.source
            );
        }
    }
}
