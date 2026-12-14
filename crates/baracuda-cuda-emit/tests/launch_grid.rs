// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::LaunchGrid` (ROADMAP U49): `Cuda::lower_launch_module` on the published fixture and on a three-level module, and the
//! refusals. With `BARACUDA_DUMP_LAUNCH=<dir>` the emitted sources are written there for an out-of-band `nvcc -rdc=true` check.

use baracuda_cuda_emit::Cuda;
use unpopped::backend::{Backend, GeneratedKernel, LowerError};
use unpopped::exec::{AllocDecl, Extent, MemorySpace};
use unpopped::fixtures::{Fixture, fixtures};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{CallArg, LaunchStream, LocalDecl, Module, Param, Stmt, check_module};
use unpopped_vocab::ElementKind;

fn fixture() -> (Module, u32) {
    for (name, fx) in fixtures() {
        if name == "LaunchGrid" {
            match fx {
                Fixture::Module { module, entry } => return (module, entry),
                other => panic!("the LaunchGrid fixture is a module: {other:?}"),
            }
        }
    }
    panic!("no LaunchGrid fixture");
}

fn dump(name: &str, k: &GeneratedKernel) {
    if let Ok(dir) = std::env::var("BARACUDA_DUMP_LAUNCH") {
        std::fs::write(format!("{dir}/{name}.cu"), &k.source).expect("write the dump");
    }
}

fn detail(r: Result<GeneratedKernel, LowerError>) -> String {
    match r {
        Err(LowerError::UnsupportedKernel { detail }) => detail,
        other => panic!("expected a typed refusal: {other:?}"),
    }
}

#[test]
fn the_published_fixture_lowers_to_two_kernels_and_a_launch() {
    let (module, entry) = fixture();
    let k = Cuda.lower_launch_module(&module, entry).expect("lowers");
    dump("fixture", &k);
    let src = &k.source;
    assert_eq!(k.name, "baracuda_cuda_kernel_launch_grid");
    // The child is declared before the parent that names it, and defined once.
    let proto = src.find("baracuda_cuda_kernel_child(unsigned int* p0, Args_child a);");
    let call =
        src.find("baracuda_cuda_kernel_child<<<dim3(_gx, _gy, _gz), dim3(1, 1, 1)>>>(p0, _ca);");
    assert!(proto.expect("prototype") < call.expect("launch"), "{src}");
    for line in [
        "_ca.b0_shape[0] = a.b0_shape[0];",
        "_ca.b0_stride[0] = a.b0_stride[0];",
        "_ca.b0_base = a.b0_base;",
        "if (_gx == 0u || _gy == 0u || _gz == 0u) __trap();",
        "if (cudaGetLastError() != cudaSuccess) __trap();",
        "for CUDA on NVIDIA only (board 539)",
    ] {
        assert!(src.contains(line), "missing {line}: {src}");
    }
    let requires = &k.interface().expect("interface").requires;
    assert!(
        requires.iter().any(|r| r.contains("cudadevrt")),
        "{requires:?}"
    );
}

#[test]
fn the_entry_alone_is_refused() {
    let (module, entry) = fixture();
    let d = detail(Cuda.lower_kernel(&module.fns[entry as usize]));
    assert!(d.contains("ill-formed"), "{d}");
}

#[test]
fn a_max_depth_is_refused_by_name() {
    let (mut module, entry) = fixture();
    module.fns[1] = module.fns[1].clone().with_max_depth(2);
    check_module(&module, entry).expect("the control module must pass the checker");
    let d = detail(Cuda.lower_launch_module(&module, entry));
    assert!(d.contains("max_depth"), "{d}");
}

#[test]
fn a_scalar_argument_reaches_the_launched_child() {
    let (mut module, entry) = fixture();
    let child = &mut module.fns[1];
    let local = child.locals.len() as u32;
    child.locals.push(LocalDecl::scalar(ElementKind::U32));
    child
        .params
        .push(Param::scalar("n", ElementKind::U32, local));
    let Stmt::LaunchGrid { args, .. } = &mut module.fns[0].body.0[0] else {
        panic!("the fixture's first statement is the launch");
    };
    args.push(CallArg::Scalar(ScalarExpr::ConstInt(7, ElementKind::U32)));
    let k = Cuda.lower_launch_module(&module, entry).expect("lowers");
    dump("scalar", &k);
    assert!(k.source.contains("_ca.s1 = 7u;"), "{}", k.source);
}

#[test]
fn a_max_depth_without_a_launch_still_lowers() {
    let (module, _) = fixture();
    let k = module.fns[1].clone().with_max_depth(2);
    Cuda.lower_kernel(&k).expect("lowers");
}

/// The fixture grown to three levels: the entry launches `child` under two block shapes (streams `FireAndForget` and `Tail`), and
/// `child` launches `leaf`.
fn three_levels() -> (Module, u32) {
    let (mut module, entry) = fixture();
    let mut leaf = module.fns[1].clone();
    leaf.name = "leaf".into();
    module.fns.push(leaf);
    let launch = module.fns[0].body.0[0].clone();
    let with = |callee: u32, block: [u32; 3], stream: LaunchStream| {
        let mut s = launch.clone();
        let Stmt::LaunchGrid {
            callee: c,
            block: b,
            stream: st,
            ..
        } = &mut s
        else {
            panic!("the fixture's first statement is the launch: {s:?}");
        };
        (*c, *b, *st) = (callee, block, stream);
        s
    };
    module.fns[1]
        .body
        .0
        .push(with(2, [1, 1, 1], LaunchStream::Null));
    module.fns[0].body.0 = vec![
        with(1, [2, 1, 1], LaunchStream::FireAndForget),
        with(1, [4, 1, 1], LaunchStream::Tail),
    ];
    (module, entry)
}

#[test]
fn nested_launches_streams_and_block_shapes() {
    let (module, entry) = three_levels();
    let k = Cuda.lower_launch_module(&module, entry).expect("lowers");
    dump("three_levels", &k);
    let src = &k.source;
    for line in [
        "baracuda_cuda_kernel_child_b2x1x1<<<dim3(_gx, _gy, _gz), dim3(2, 1, 1), 0, cudaStreamFireAndForget>>>(p0, _ca);",
        "baracuda_cuda_kernel_child_b4x1x1<<<dim3(_gx, _gy, _gz), dim3(4, 1, 1), 0, cudaStreamTailLaunch>>>(p0, _ca);",
        "baracuda_cuda_kernel_leaf<<<dim3(_gx, _gy, _gz), dim3(1, 1, 1)>>>(p0, _ca);",
    ] {
        assert!(src.contains(line), "missing {line}: {src}");
    }
    // One definition of the grandchild, however many parents launch it.
    assert_eq!(src.matches("struct Args_leaf {").count(), 1, "{src}");
}

/// ROADMAP S5: a device-side launch passes no dynamic shared size, so a launched function with a launch-sized array is refused.
#[test]
fn a_launched_function_with_a_launch_sized_array_is_refused_by_name() {
    let (mut module, entry) = fixture();
    let child = &mut module.fns[1];
    let local = child.locals.len() as u32;
    child.locals.push(LocalDecl::scalar(ElementKind::U32));
    child
        .params
        .push(Param::scalar("n", ElementKind::U32, local));
    child.allocs.push(AllocDecl::new(
        "scratch",
        MemorySpace::Shared,
        ElementKind::U32,
        Extent::Param(local),
    ));
    let Stmt::LaunchGrid { args, .. } = &mut module.fns[0].body.0[0] else {
        panic!("the fixture's first statement is the launch");
    };
    args.push(CallArg::Scalar(ScalarExpr::ConstInt(7, ElementKind::U32)));
    check_module(&module, entry).expect("the control module must pass the checker");
    let d = detail(Cuda.lower_launch_module(&module, entry));
    assert!(d.contains("dynamic allocation"), "{d}");
}
