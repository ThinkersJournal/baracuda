// SPDX-License-Identifier: MIT OR Apache-2.0
//! **The shared Unpopped conformance corpus through this emitter** (ROADMAP S7): each
//! [`unpopped::launch_cases`] case is lowered, compiled with NVRTC, launched on the GPU and compared
//! with the bytes unpopped's launch interpreter leaves in every buffer.
//!
//! One command:
//!
//! ```text
//! cargo gpu-test -p baracuda-cuda-emit --features nvrtc,device-tests --test conformance -- --nocapture
//! ```
//!
//! `BARACUDA_CONFORMANCE_CASE=<substring>` runs only the cases whose name contains it (a filter that
//! matches nothing fails). The corpus grows in unpopped; a new case is picked up with the pin, and
//! [`device::run`] takes any launched kernel and its arguments, so a kernel outside the corpus can be
//! checked against the oracle the same way. Without the features this file only checks that every case
//! lowers and reports the interface the kernel implies.

use baracuda_cuda_emit::Cuda;
use unpopped::backend::Backend;
use unpopped::kernel_interface::KernelInterface;
use unpopped::launch_cases::launch_cases;

/// The corpus cases this emitter declines by name: lowering returns the typed `UnsupportedKernel` error naming the
/// kernel and its reason, and nothing is emitted for them. A case leaves this list when it lowers, and the test below
/// fails if the declined set differs from it in either direction. None is declined now: the two 4-bit cases lower to
/// a shift and a mask (and, for `i4`, a sign extension) of the packed byte.
const DECLINED_BY_NAME: [&str; 0] = [];

/// `Some(reason)` when the emitter declines `case` with its typed unsupported-kernel error; any other lowering error
/// is a defect and panics.
fn declined(case: &unpopped::launch_cases::LaunchCase) -> Option<String> {
    match Cuda.lower_kernel(&case.kernel) {
        Ok(_) => None,
        Err(e) => {
            let text = format!("{e:?}");
            assert!(
                text.starts_with("UnsupportedKernel"),
                "{}: not a decline by name: {text}",
                case.name
            );
            Some(text)
        }
    }
}

#[test]
fn every_corpus_case_lowers_with_the_kernels_interface() {
    let cases = launch_cases();
    assert!(!cases.is_empty(), "the corpus is empty");
    let mut declined_names = Vec::new();
    for case in &cases {
        if let Some(why) = declined(case) {
            eprintln!("conformance {}: declined by name: {why}", case.name);
            declined_names.push(case.name.as_str());
            continue;
        }
        let g = Cuda
            .lower_kernel(&case.kernel)
            .unwrap_or_else(|e| panic!("{}: {e:?}", case.name));
        let got = g
            .interface()
            .unwrap_or_else(|| panic!("{}: no interface", case.name));
        let want = KernelInterface::of(&case.kernel);
        assert_eq!(got.launch, want.launch, "{}", case.name);
        assert_eq!(got.params, want.params, "{}", case.name);
    }
    assert_eq!(
        declined_names,
        DECLINED_BY_NAME.to_vec(),
        "the cases declined by name differ from DECLINED_BY_NAME"
    );
}

/// The four 16-bit float cases lower with the native half operation alone: the printed text names it and carries no
/// conversion (no widening to `float`, no `cvt`). The load/store wrapper prints same-type identity casts such as
/// `(__half)(p0[_o])`; those convert nothing and are not banned.
#[test]
fn the_half_cases_print_the_native_operation_and_no_conversion() {
    let cases = launch_cases();
    for (name, native) in [
        ("f16_add", "__hadd("),
        ("bf16_add", "__hadd("),
        ("f16_fma", "__hfma("),
        ("bf16_fma", "__hfma("),
    ] {
        let case = cases.iter().find(|c| c.name == name).expect("corpus case");
        let g = Cuda.lower_kernel(&case.kernel).expect("lowers");
        assert!(
            g.source.contains(native),
            "{name}: no `{native}`:\n{}",
            g.source
        );
        for banned in [
            "cvt",
            "(float)",
            "__half2float",
            "__bfloat162float",
            "__float2",
        ] {
            assert!(
                !g.source.contains(banned),
                "{name}: the text carries `{banned}`:\n{}",
                g.source
            );
        }
    }
}

/// The two 4-bit cases widen a packed element to `I32` exactly: the printed text shifts and masks the packed byte
/// (and sign-extends an `i4`) and prints no conversion instruction.
#[test]
fn the_four_bit_cases_print_a_shift_and_a_mask_and_no_conversion() {
    let cases = launch_cases();
    for (name, signed) in [("u4_copy", false), ("i4_copy", true)] {
        let case = cases.iter().find(|c| c.name == name).expect("corpus case");
        let g = Cuda.lower_kernel(&case.kernel).expect("lowers");
        assert!(
            g.source.contains(">> 1]") || g.source.contains(">> 1] >>"),
            "{name}: no byte index:\n{}",
            g.source
        );
        assert!(
            g.source.contains("& 15"),
            "{name}: no nibble mask:\n{}",
            g.source
        );
        assert_eq!(
            g.source.contains("^ 8) - 8"),
            signed,
            "{name}: sign extension:\n{}",
            g.source
        );
        for banned in ["cvt", "(float)", "__half2float", "__float2", "__int2"] {
            assert!(
                !g.source.contains(banned),
                "{name}: the text carries `{banned}`:\n{}",
                g.source
            );
        }
    }
}

#[cfg(all(feature = "nvrtc", feature = "device-tests"))]
mod device {
    use super::*;
    use baracuda_cuda_emit::NvrtcCompiler;
    use baracuda_driver::{Context, Device, DeviceBuffer, Module, Stream, init};
    use unpopped::ir::{Expr, OpDef, ScalarExpr, UnaryOp, input};
    use unpopped::jit::Compiler;
    use unpopped::kernel::{KernelFn, ParamKind};
    use unpopped::kernel_lift::lift_elementwise_opdef_launched;
    use unpopped::launch_cases::LaunchCase;
    use unpopped::oracle::TypedBuffer;
    use unpopped::oracle::kernel_eval::KernelArg;
    use unpopped::oracle::kernel_launch::run_launch;
    use unpopped_vocab::{ElementKind, TargetId};

    /// The classic kernel-parameter limit, in 8-byte words (the emitter declines a larger block).
    const BLOCK_WORDS: usize = 512;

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

    fn width(t: ElementKind) -> usize {
        match t {
            ElementKind::I32 | ElementKind::U32 | ElementKind::F32 => 4,
            ElementKind::I64 | ElementKind::U64 | ElementKind::F64 => 8,
            other => panic!("parameter block field of type {other:?}: teach the runner its width"),
        }
    }

    /// Lower, compile, launch and read back: the storage of every buffer argument, by parameter index.
    fn run(g: &Gpu, k: &KernelFn, args: &[KernelArg]) -> Vec<(usize, Vec<u8>)> {
        let name = &k.name;
        let l = Cuda
            .lower_kernel(k)
            .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        let i = l.interface().expect("interface");
        assert!(
            i.compiler_args.is_empty(),
            "{name}: the runner passes no compiler arguments, the kernel needs {:?}",
            i.compiler_args
        );
        assert!(i.dynamic_shared.is_empty(), "{name}: dynamic shared memory");
        assert_eq!(args.len(), i.params.len(), "{name}: argument count");
        let block = i.params_block.as_ref().expect("an argument block");
        assert!(!block.by_address, "{name}: a by-address block");
        let launch = i.launch.as_ref().expect("a launched kernel");

        let mut words = [0u64; BLOCK_WORDS];
        assert!(block.size as usize <= BLOCK_WORDS * 8, "{name}: block size");
        let mut bytes = vec![0u8; block.size as usize];
        for f in &block.fields {
            let value = field_value(&f.name, f.ty, args);
            let (at, n) = (f.offset as usize, width(f.ty));
            bytes[at..at + n].copy_from_slice(&value.to_le_bytes()[..n]);
        }
        for (w, c) in words.iter_mut().zip(bytes.chunks(8)) {
            let mut le = [0u8; 8];
            le[..c.len()].copy_from_slice(c);
            *w = u64::from_le_bytes(le);
        }

        let mut buffers = Vec::new();
        for (p, (param, arg)) in i.params.iter().zip(args).enumerate() {
            match (&param.kind, arg) {
                (ParamKind::Buffer { .. }, KernelArg::Buffer(b)) => {
                    let d = DeviceBuffer::<u8>::from_slice(&g.ctx, &b.bytes).expect("upload");
                    buffers.push((p, d, b.bytes.len()));
                }
                (ParamKind::Scalar { .. }, KernelArg::Int(_))
                | (ParamKind::Struct { .. }, KernelArg::Struct(_)) => {}
                other => panic!("{name}: parameter {p}: the runner does not pass {other:?}"),
            }
        }
        let pointers: Vec<_> = buffers.iter().map(|(_, d, _)| d.as_raw()).collect();

        let ptx =
            g.cc.compile(&l.source, &l.name, 10_000)
                .unwrap_or_else(|e| panic!("{name}: {e}\n{}", l.source));
        let module =
            Module::load_ptx(&g.ctx, &String::from_utf8(ptx).expect("utf8")).expect("load");
        let symbol = i.entry_symbol.as_deref().unwrap_or(&l.name);
        let func = module.get_function(symbol).expect("function");
        let [bx, by, bz] = launch.block;
        let [gx, gy, gz] = launch.grid;
        let mut call = func
            .launch()
            .grid((gx, gy, gz))
            .block((bx, by, bz))
            .stream(&g.stream);
        for p in &pointers {
            call = call.arg(p);
        }
        // SAFETY: the arguments are the buffer pointers in parameter order and then the by-value block built from the
        // emitted `params_block` (the source `static_assert`s its size); `words` covers the whole block, and the
        // buffers live until the synchronise below.
        unsafe { call.arg(&words).launch() }.expect("launch");
        g.stream.synchronize().expect("sync");

        buffers
            .into_iter()
            .map(|(p, d, len)| {
                let mut out = vec![0u8; len];
                d.copy_to_host(&mut out).expect("download");
                (p, out)
            })
            .collect()
    }

    /// The value of block field `name`: `b<i>_shape<d>`, `b<i>_stride<d>`, `b<i>_base`, `s<i>` or
    /// `p<i>_f<j>` (field `j` of struct parameter `i`), as the integer whose low bytes fill the field.
    fn field_value(name: &str, ty: ElementKind, args: &[KernelArg]) -> i128 {
        let (kind, rest) = name.split_at(1);
        let (index, member) = rest.split_once('_').unwrap_or((rest, ""));
        let p: usize = index.parse().unwrap_or_else(|_| panic!("field {name}"));
        match (kind, &args[p]) {
            ("s", KernelArg::Int(v)) if member.is_empty() => *v,
            ("p", KernelArg::Struct(fields)) => {
                let j: usize = member
                    .strip_prefix('f')
                    .and_then(|d| d.parse().ok())
                    .unwrap_or_else(|| panic!("field {name}"));
                match (&fields[j], ty) {
                    (KernelArg::Int(v), _) => *v,
                    (KernelArg::Float(x), ElementKind::F32) => i128::from((*x as f32).to_bits()),
                    (KernelArg::Float(x), ElementKind::F64) => i128::from(x.to_bits()),
                    other => panic!("field {name}: {other:?}"),
                }
            }
            ("b", KernelArg::Buffer(b)) => {
                let axis = |prefix: &str| -> Option<usize> {
                    member.strip_prefix(prefix).and_then(|d| d.parse().ok())
                };
                if member == "base" {
                    i128::from(b.base_offset)
                } else if let Some(d) = axis("shape") {
                    i128::from(b.shape[d])
                } else if let Some(d) = axis("stride") {
                    i128::from(b.strides[d])
                } else {
                    panic!("field {name}")
                }
            }
            other => panic!("field {name}: {other:?}"),
        }
    }

    fn is_nan(t: ElementKind, bytes: &[u8]) -> bool {
        match t {
            ElementKind::F32 => f32::from_le_bytes(bytes.try_into().expect("4")).is_nan(),
            ElementKind::F64 => f64::from_le_bytes(bytes.try_into().expect("8")).is_nan(),
            _ => false,
        }
    }

    /// The distance in ULPs between two `F32` bit patterns; two NaNs are 0 apart and a NaN is infinitely far from a number.
    fn ulp_distance(a: u32, b: u32) -> u64 {
        let (x, y) = (f32::from_bits(a), f32::from_bits(b));
        if x.is_nan() || y.is_nan() {
            return if x.is_nan() && y.is_nan() {
                0
            } else {
                u64::MAX
            };
        }
        // Sign-magnitude to a monotonic integer line.
        let line = |v: u32| {
            let m = i64::from(v & 0x7fff_ffff);
            if v >> 31 == 0 { m } else { -m }
        };
        line(a).abs_diff(line(b))
    }

    /// ULP distance between two 16-bit floats (`F16` or `Bf16`); any NaN agrees with any NaN.
    fn ulp_distance16(kind: ElementKind, a: u16, b: u16) -> u64 {
        let nan = |v: u16| match kind {
            ElementKind::F16 => (v & 0x7c00) == 0x7c00 && (v & 0x03ff) != 0,
            _ => (v & 0x7f80) == 0x7f80 && (v & 0x007f) != 0,
        };
        if nan(a) || nan(b) {
            return if nan(a) && nan(b) { 0 } else { u64::MAX };
        }
        let line = |v: u16| {
            let m = i64::from(v & 0x7fff);
            if v >> 15 == 0 { m } else { -m }
        };
        line(a).abs_diff(line(b))
    }

    /// Compare one case; returns the number of output elements compared, or says how the device differs.
    fn check(g: &Gpu, case: &LaunchCase) -> Result<usize, String> {
        let got = run(g, &case.kernel, &case.args);
        let mut compared = 0;
        for (p, device) in &got {
            let KernelArg::Buffer(input) = &case.args[*p] else {
                unreachable!("`run` returns buffers")
            };
            let Some((_, want)) = case.expected.iter().find(|(e, _)| e == p) else {
                if device != &input.bytes {
                    return Err(format!("parameter {p} is not an output and changed"));
                }
                continue;
            };
            if device.len() != want.bytes.len() {
                return Err(format!("parameter {p}: length"));
            }
            if case.ulps == 0 {
                let width = device.len() / want.shape.iter().product::<i64>() as usize;
                for (n, (d, w)) in device
                    .chunks(width)
                    .zip(want.bytes.chunks(width))
                    .enumerate()
                {
                    // At 0 ULPs the bytes must match, except that any NaN agrees with any NaN.
                    if d != w && !(is_nan(want.dtype, d) && is_nan(want.dtype, w)) {
                        return Err(format!(
                            "parameter {p} element {n}: device {d:?} != oracle {w:?}"
                        ));
                    }
                    compared += 1;
                }
            } else {
                if matches!(want.dtype, ElementKind::F16 | ElementKind::Bf16) {
                    for (n, (d, w)) in device.chunks(2).zip(want.bytes.chunks(2)).enumerate() {
                        let d = u16::from_le_bytes(d.try_into().expect("2"));
                        let w = u16::from_le_bytes(w.try_into().expect("2"));
                        let off = ulp_distance16(want.dtype, d, w);
                        if off > case.ulps {
                            return Err(format!(
                                "parameter {p} element {n}: device {d:#06x}, oracle {w:#06x}, {off} ULPs > {}",
                                case.ulps
                            ));
                        }
                        compared += 1;
                    }
                    continue;
                }
                if want.dtype != ElementKind::F32 {
                    return Err(format!("a ULP bound on {:?}", want.dtype));
                }
                for (n, (d, w)) in device.chunks(4).zip(want.bytes.chunks(4)).enumerate() {
                    let d = u32::from_le_bytes(d.try_into().expect("4"));
                    let w = u32::from_le_bytes(w.try_into().expect("4"));
                    let off = ulp_distance(d, w);
                    if off > case.ulps {
                        return Err(format!(
                            "parameter {p} element {n}: device {d:#010x}, oracle {w:#010x}, {off} ULPs > {}",
                            case.ulps
                        ));
                    }
                    compared += 1;
                }
            }
        }
        if compared == 0 {
            return Err("nothing was compared".into());
        }
        Ok(compared)
    }

    #[test]
    fn the_device_matches_the_oracle_on_the_corpus() {
        let filter = std::env::var("BARACUDA_CONFORMANCE_CASE").unwrap_or_default();
        let cases: Vec<_> = launch_cases()
            .into_iter()
            .filter(|c| c.name.contains(&filter))
            .collect();
        assert!(!cases.is_empty(), "no corpus case matches `{filter}`");
        let g = gpu();
        let mut failed = Vec::new();
        for case in &cases {
            if declined(case).is_some() {
                eprintln!("conformance {}: declined by name (not run)", case.name);
                continue;
            }
            match check(&g, case) {
                Ok(n) => eprintln!("conformance {}: {n} elements agree", case.name),
                Err(why) => {
                    eprintln!("conformance {}: FAILED: {why}", case.name);
                    failed.push(case.name.clone());
                }
            }
        }
        assert!(
            failed.is_empty(),
            "{} of {} cases differ from the oracle: {failed:?}",
            failed.len(),
            cases.len()
        );
    }

    /// `out[i] = op(x[i])` for every exactly rounded float `Unary` the emitter lowers, over signed zeros, halfway
    /// values, subnormals, infinities and a NaN, checked like a corpus case with the oracle's result at 0 ULPs.
    #[test]
    fn the_device_matches_the_oracle_on_the_exact_float_unary_operators() {
        const X: [f64; 16] = [
            0.0,
            -0.0,
            0.5,
            -0.5,
            1.5,
            -2.5,
            2.0,
            -7.25,
            1e-40,
            -1e-40,
            3.4e38,
            -3.4e38,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            8_388_609.0,
        ];
        let g = gpu();
        let mut compared = 0;
        for t in [ElementKind::F32, ElementKind::F64] {
            let bytes: Vec<u8> = X
                .iter()
                .flat_map(|&v| match t {
                    ElementKind::F32 => (v as f32).to_le_bytes().to_vec(),
                    _ => v.to_le_bytes().to_vec(),
                })
                .collect();
            let n = X.len() as i64;
            let buffer = |b: Vec<u8>| TypedBuffer::new(t, vec![n], vec![1], b);
            for op in [
                UnaryOp::Neg,
                UnaryOp::Abs,
                UnaryOp::Sqrt,
                UnaryOp::Floor,
                UnaryOp::Ceil,
                UnaryOp::Trunc,
                UnaryOp::Round,
            ] {
                let body = ScalarExpr::Unary(op, Box::new(input(0).0));
                let opdef = OpDef::elementwise("unary", 1, &[t], Expr(body));
                let kernel = lift_elementwise_opdef_launched(&opdef, t, 1, 8, 2).expect("lifts");
                let args = vec![
                    KernelArg::Buffer(buffer(bytes.clone())),
                    KernelArg::Buffer(buffer(vec![0; bytes.len()])),
                    KernelArg::Int(i128::from(n)),
                ];
                let mut oracle = args.clone();
                run_launch(&kernel, &mut oracle).expect("oracle");
                let KernelArg::Buffer(want) = oracle.swap_remove(1) else {
                    unreachable!("parameter 1 is the output")
                };
                let got = run(&g, &kernel, &args);
                let width = bytes.len() / X.len();
                for (lane, (d, w)) in got[1]
                    .1
                    .chunks(width)
                    .zip(want.bytes.chunks(width))
                    .enumerate()
                {
                    assert!(
                        d == w || (is_nan(t, d) && is_nan(t, w)),
                        "{t:?} {op:?}({}): device {d:?} != oracle {w:?}",
                        X[lane]
                    );
                    compared += 1;
                }
            }
        }
        assert_eq!(compared, 2 * 7 * X.len());
    }

    /// The comparison can fail: a changed expected byte is reported, on an exact case and on a ULP-bounded one.
    #[test]
    fn a_wrong_expectation_is_reported() {
        let g = gpu();
        let mut seen = [false; 2];
        for mut case in launch_cases() {
            let which = usize::from(case.ulps != 0);
            if seen[which] {
                continue;
            }
            seen[which] = true;
            assert!(check(&g, &case).is_ok(), "control: {}", case.name);
            // Bit 22 of the first element: large in every dtype the corpus has, F32 included.
            case.expected[0].1.bytes[2] ^= 0x40;
            let why = check(&g, &case).expect_err(&case.name);
            assert!(why.contains("element 0"), "{}: {why}", case.name);
        }
        assert_eq!(seen, [true, true], "an exact and a ULP-bounded case");
    }
}
