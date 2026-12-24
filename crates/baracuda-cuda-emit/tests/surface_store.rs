// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::SurfaceStore` prints as one unformatted `sust.b` instruction with its boundary mode (NVIDIA only). The text is printed and
//! compiled with NVRTC by the device test below; it is a test only and is not part of any release artifact. The address fields are
//! printed as the IR gives them and are not computed here.

use baracuda_cuda_emit::Cuda;
use unpopped::backend::Backend;
use unpopped::fixtures::{Fixture, fixtures};
use unpopped::kernel::{KernelFn, Stmt, SurfaceBoundary};

fn surface_store() -> KernelFn {
    for (name, fx) in fixtures() {
        if name == "SurfaceStore" {
            let Fixture::Kernel(k) = fx else {
                panic!("the SurfaceStore fixture is a kernel")
            };
            return k;
        }
    }
    panic!("no SurfaceStore fixture");
}

fn with_boundary(boundary: SurfaceBoundary) -> KernelFn {
    let mut k = surface_store();
    for s in &mut k.body.0 {
        if let Stmt::SurfaceStore { boundary: b, .. } = s {
            *b = boundary;
        }
    }
    k
}

#[test]
fn a_surface_store_prints_its_instruction_and_boundary_mode() {
    for (boundary, mode) in [
        (SurfaceBoundary::Trap, "trap"),
        (SurfaceBoundary::Clamp, "clamp"),
        (SurfaceBoundary::Zero, "zero"),
    ] {
        let g = Cuda
            .lower_kernel(&with_boundary(boundary))
            .unwrap_or_else(|e| panic!("{mode}: {e:?}"));
        let want = format!("sust.b.1d.b32.{mode} [%0, {{%1}}], {{%2}};");
        assert!(
            g.source.contains(&want),
            "{mode}: no `{want}`:\n{}",
            g.source
        );
        for banned in ["cvt", "tex", "suld"] {
            assert!(
                !g.source.contains(banned),
                "{mode}: the text carries `{banned}`:\n{}",
                g.source
            );
        }
    }
}

#[cfg(all(feature = "nvrtc", feature = "device-tests"))]
mod device {
    use super::*;
    use baracuda_cuda_emit::NvrtcCompiler;
    use unpopped::jit::Compiler;
    use unpopped_vocab::TargetId;

    #[test]
    fn the_printed_surface_store_compiles_for_sm89() {
        for boundary in [
            SurfaceBoundary::Trap,
            SurfaceBoundary::Clamp,
            SurfaceBoundary::Zero,
        ] {
            let k = with_boundary(boundary);
            let g = Cuda.lower_kernel(&k).expect("lowers");
            let c =
                NvrtcCompiler::new(TargetId::parse("cuda:sm89").expect("token")).expect("nvrtc");
            c.compile(&g.source, &g.name, 10_000)
                .unwrap_or_else(|e| panic!("{boundary:?}: {e}\n{}", g.source));
        }
    }
}
