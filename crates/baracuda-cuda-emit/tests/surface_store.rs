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

/// The x coordinate of an unformatted store is in bytes: the printed operand is the IR's element index times the element size
/// (4 for the `F32` fixture), a plain multiply. This pins the scaled text.
#[test]
fn the_x_coordinate_is_printed_as_the_element_index_times_the_element_size() {
    let g = Cuda
        .lower_kernel(&with_boundary(SurfaceBoundary::Clamp))
        .expect("lowers");
    let line = g
        .source
        .lines()
        .find(|l| l.contains("sust.b"))
        .expect("one sust.b line");
    assert!(
        line.contains("\"r\"((int)((") && line.contains(") * 4))"),
        "x is not scaled to bytes:\n{line}"
    );
    // Only the one multiply: no other address arithmetic is printed on the line.
    assert_eq!(line.matches('*').count(), 1, "{line}");
}

/// Fails if the scale is dropped: the unscaled operand `(int)(<index>)` must not stand for x.
#[test]
fn dropping_the_scale_would_be_caught() {
    let g = Cuda
        .lower_kernel(&with_boundary(SurfaceBoundary::Zero))
        .expect("lowers");
    let line = g
        .source
        .lines()
        .find(|l| l.contains("sust.b"))
        .expect("one sust.b line");
    let after = line.split(":: ").nth(1).expect("operands");
    let x = after.split(", ").nth(1).expect("the x operand");
    assert!(x.contains("* 4"), "the x operand carries no scale: {x}");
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
