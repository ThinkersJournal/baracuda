// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::Call`: each called function is emitted once as a plain `__device__` function and called plainly at each site. A pointer
//! parameter is a native `T*` function parameter of its written space, passed by value; a scalar result is an ordinary return. The
//! emitted text carries no clone, overload, template, mangled name, inlining hint or extra argument for the space.

use baracuda_cuda_emit::Cuda;
use unpopped::exec::{ExecId, LaunchShape, MemorySpace};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, CallArg, KernelFn, LocalDecl, Module, Param, Place, PtrBase, PtrExpr, Stmt,
    check_module,
};
use unpopped_vocab::ElementKind;

const U32: ElementKind = ElementKind::U32;
const G: MemorySpace = MemorySpace::Global;

fn tid() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}

fn u(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(v.into(), U32)
}

fn via(local: u32) -> Place {
    Place::Ptr {
        local,
        offset: ScalarExpr::ConstInt(0, ElementKind::I32),
    }
}

fn entry(body: Vec<Stmt>) -> KernelFn {
    KernelFn::new(
        "main",
        U32,
        vec![
            Param::buffer("x", U32, BufferRole::ReadWrite, Some(1)),
            Param::buffer("r", U32, BufferRole::Read, Some(1)),
        ],
        vec![
            LocalDecl::pointer(U32, G),
            LocalDecl::pointer(U32, G),
            LocalDecl::scalar(U32),
        ],
        Block(body),
    )
    .with_launch(LaunchShape::new([4, 1, 1], [1, 1, 1]))
}

fn point(local: u32, buffer: u32) -> Stmt {
    Stmt::SetPtr {
        local,
        value: PtrExpr::Base {
            base: PtrBase::Buffer(buffer),
            index: tid(),
        },
    }
}

fn call(callee: u32, args: Vec<CallArg>, result: Option<u32>) -> Stmt {
    Stmt::Call {
        callee,
        args,
        result,
    }
}

/// `put(p)`: `*p = 7` through a pointer parameter of the given role and space.
fn put(role: BufferRole, space: MemorySpace) -> KernelFn {
    KernelFn::new(
        "put",
        U32,
        vec![Param::pointer("p", (U32, space), role, 0)],
        vec![LocalDecl::pointer(U32, space)],
        Block(vec![Stmt::Store {
            place: via(0),
            value: u(7),
        }]),
    )
}

/// `peek(p)`: reads `*p` into the result local.
fn peek() -> KernelFn {
    KernelFn::new(
        "peek",
        U32,
        vec![Param::pointer("p", (U32, G), BufferRole::Read, 0)],
        vec![LocalDecl::pointer(U32, G), LocalDecl::scalar(U32)],
        Block(vec![Stmt::Load {
            local: 1,
            place: via(0),
        }]),
    )
    .with_result(1)
}

fn lowered(m: &Module) -> String {
    check_module(m, 0).expect("the module checks");
    Cuda.lower_launch_module(m, 0).expect("lowers").source
}

#[test]
fn a_pointer_parameter_is_a_native_pointer_of_a_plain_device_function() {
    let m = Module::new(vec![
        entry(vec![
            point(0, 0),
            call(1, vec![CallArg::Ptr(0)], None),
            call(1, vec![CallArg::Ptr(0)], None),
        ]),
        put(BufferRole::ReadWrite, G),
    ]);
    let src = lowered(&m);
    let def = "__device__ void baracuda_cuda_fn_put(unsigned int* l0, Args_fn_put a)";
    assert!(src.contains(&format!("{def} {{")), "{src}");
    // One definition (and one prototype) for two call sites, and two plain calls.
    assert_eq!(src.matches(def).count(), 2, "{src}");
    assert_eq!(
        src.matches("baracuda_cuda_fn_put(l0, _ca);").count(),
        2,
        "{src}"
    );
    for banned in [
        "template",
        "__forceinline__",
        "__noinline__",
        "__global__ void baracuda_cuda_fn_put",
    ] {
        assert!(!src.contains(banned), "{banned} in\n{src}");
    }
}

#[test]
fn a_read_only_pointer_parameter_is_const_and_a_result_is_an_ordinary_return() {
    let m = Module::new(vec![
        entry(vec![
            point(0, 1),
            call(1, vec![CallArg::Ptr(0)], Some(2)),
            Stmt::Store {
                place: Place::Logical {
                    buffer: 0,
                    coords: vec![tid()],
                },
                value: ScalarExpr::Local(2),
            },
        ]),
        peek(),
    ]);
    let src = lowered(&m);
    assert!(
        src.contains(
            "__device__ unsigned int baracuda_cuda_fn_peek(const unsigned int* l0, Args_fn_peek a)"
        ),
        "{src}"
    );
    assert!(src.contains("return l1;"), "{src}");
    assert!(
        src.contains("l2 = (unsigned int)(baracuda_cuda_fn_peek(l0, _ca));"),
        "{src}"
    );
}

#[test]
fn a_pointer_that_may_name_any_space_is_not_a_parameter() {
    let m = Module::new(vec![
        entry(vec![point(0, 0), call(1, vec![CallArg::Ptr(0)], None)]),
        put(BufferRole::ReadWrite, MemorySpace::Generic),
    ]);
    // Refused by the checker, or by lowering: it never lowers.
    assert!(
        check_module(&m, 0).is_err() || Cuda.lower_launch_module(&m, 0).is_err(),
        "a Generic pointer parameter lowered"
    );
}

#[cfg(feature = "nvrtc")]
#[test]
fn the_emitted_module_compiles() {
    use baracuda_cuda_emit::NvrtcCompiler;
    use unpopped::jit::Compiler as _;
    use unpopped_vocab::ArchSku;
    let cc = NvrtcCompiler::new(ArchSku::Sm89.into()).expect("Sm89 is a well-formed cuda: target");
    let m = Module::new(vec![
        entry(vec![
            point(0, 0),
            point(1, 1),
            call(1, vec![CallArg::Ptr(0)], None),
            call(2, vec![CallArg::Ptr(1)], Some(2)),
            Stmt::Store {
                place: Place::Logical {
                    buffer: 0,
                    coords: vec![tid()],
                },
                value: ScalarExpr::Local(2),
            },
        ]),
        put(BufferRole::ReadWrite, G),
        peek(),
    ]);
    check_module(&m, 0).expect("checks");
    let g = Cuda.lower_launch_module(&m, 0).expect("lowers");
    cc.compile(&g.source, &g.name, 10_000)
        .unwrap_or_else(|e| panic!("{e}\n{}", g.source));
}

/// On the device: `put` writes 7 through one pointer, `peek` reads through two, and the results are summed: `x[t] = r[t] + 7`.
#[cfg(all(feature = "nvrtc", feature = "device-tests"))]
#[test]
fn called_functions_run_on_the_device() {
    use baracuda_cuda_emit::NvrtcCompiler;
    use baracuda_driver::{Context, Device, DeviceBuffer, Module as DriverModule, Stream, init};
    use unpopped::jit::Compiler as _;
    use unpopped_vocab::ArchSku;

    let mut e = entry(vec![
        point(0, 0),
        point(1, 1),
        call(1, vec![CallArg::Ptr(0)], None),
        call(2, vec![CallArg::Ptr(1)], Some(2)),
        call(2, vec![CallArg::Ptr(0)], Some(3)),
        Stmt::Store {
            place: Place::Logical {
                buffer: 0,
                coords: vec![tid()],
            },
            value: ScalarExpr::Add(
                Box::new(ScalarExpr::Local(2)),
                Box::new(ScalarExpr::Local(3)),
            ),
        },
    ]);
    e.locals.push(LocalDecl::scalar(U32));
    let m = Module::new(vec![e, put(BufferRole::ReadWrite, G), peek()]);
    check_module(&m, 0).expect("checks");
    let g = Cuda.lower_launch_module(&m, 0).expect("lowers");
    let i = g.interface().expect("interface");
    let block = i.params_block.as_ref().expect("an argument block");
    let launch = i.launch.as_ref().expect("a launch");

    init().expect("driver init");
    let ctx = Context::new(&Device::get(0).expect("device 0")).expect("context");
    let stream = Stream::new(&ctx).expect("stream");
    let cc = NvrtcCompiler::new(ArchSku::Sm89.into()).expect("Sm89 is a well-formed cuda: target");
    let ptx = cc.compile(&g.source, &g.name, 10_000).expect("compiles");
    let module =
        DriverModule::load_ptx(&ctx, &String::from_utf8(ptx).expect("utf8")).expect("load");
    let func = module
        .get_function(i.entry_symbol.as_deref().unwrap_or(&g.name))
        .expect("function");

    let words = |v: &[u32]| v.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
    let x = DeviceBuffer::<u8>::from_slice(&ctx, &words(&[0; 4])).expect("upload x");
    let r = DeviceBuffer::<u8>::from_slice(&ctx, &words(&[5, 6, 7, 8])).expect("upload r");
    let mut bytes = vec![0u8; block.size as usize];
    for f in &block.fields {
        // Every buffer is one-dimensional, four elements, unit stride, from element 0.
        let v: i64 = if f.name.ends_with("_shape0") {
            4
        } else if f.name.ends_with("_stride0") {
            1
        } else {
            0
        };
        let n = match f.ty {
            ElementKind::I32 | ElementKind::U32 => 4,
            _ => 8,
        };
        bytes[f.offset as usize..f.offset as usize + n].copy_from_slice(&v.to_le_bytes()[..n]);
    }
    let mut args = [0u64; 512];
    for (w, c) in args.iter_mut().zip(bytes.chunks(8)) {
        let mut le = [0u8; 8];
        le[..c.len()].copy_from_slice(c);
        *w = u64::from_le_bytes(le);
    }
    let [bx, by, bz] = launch.block;
    let [gx, gy, gz] = launch.grid;
    let (px, pr) = (x.as_raw(), r.as_raw());
    // SAFETY: the pointers in parameter order, then the by-value argument block the source `static_assert`s the size of.
    unsafe {
        func.launch()
            .grid((gx, gy, gz))
            .block((bx, by, bz))
            .stream(&stream)
            .arg(&px)
            .arg(&pr)
            .arg(&args)
            .launch()
    }
    .expect("launch");
    stream.synchronize().expect("sync");
    let mut out = vec![0u8; 16];
    x.copy_to_host(&mut out).expect("download");
    let got: Vec<u32> = out
        .chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(got, [12, 13, 14, 15]);
}
