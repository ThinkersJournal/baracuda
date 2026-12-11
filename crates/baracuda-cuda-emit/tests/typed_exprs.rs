// SPDX-License-Identifier: MIT OR Apache-2.0
//! Device check of the CUDA spellings of `Fma`, `Cast` and `Bitcast` (ROADMAP SA-43 / SA-44).
//!
//! Each case builds an elementwise op, generates it with [`Cuda`], compiles it with NVRTC,
//! runs it on the device and compares every output against Unpopped's oracle
//! (`unpopped::oracle::evaluate`, which computes casts from exact integers and IEEE bit
//! patterns). A disagreement is a defect in the emitter or the oracle; the two are
//! independent implementations.
//!
//! Run with `cargo gpu-test -p baracuda-cuda-emit --features nvrtc,device-tests --test typed_exprs`.
#![cfg(all(feature = "nvrtc", feature = "device-tests"))]

use ElementKind::*;
use baracuda_cuda_emit::{Cuda, NvrtcCompiler};
use baracuda_driver::{Context, Device, DeviceBuffer, Function, Module, Stream, init};
use unpopped::backend::GeneratedKernel;
use unpopped::ir::{Expr, Numerics, OpDef, QualOp, RoundMode, Saturation, UnaryOp, input, konst};
use unpopped::jit::Compiler;
use unpopped::oracle::{TypedBuffer, evaluate};
use unpopped::{build_plan, try_generate};
use unpopped_vocab::{ArchSku, ElementKind, OpCategory, OperandDesc, StructureKey, structure_key};

struct Case {
    tag: String,
    body: Expr,
    dt: ElementKind,
    out: ElementKind,
    /// One value list per input operand (all the same length).
    xs: Vec<Vec<f64>>,
}

fn bytes_of(dt: ElementKind) -> usize {
    match dt {
        I8 | U8 => 1,
        I16 | U16 => 2,
        F32 | F32Strict | I32 | U32 => 4,
        F64 | I64 => 8,
        F16 | Bf16 => 2,
        other => panic!("typed test: unsupported {other:?}"),
    }
}

/// Little-endian bytes of `v` stored as `dt`.
fn encode(v: f64, dt: ElementKind) -> Vec<u8> {
    match dt {
        F32 | F32Strict => (v as f32).to_le_bytes().to_vec(),
        F64 => v.to_le_bytes().to_vec(),
        F16 | Bf16 => {
            let bits = TypedBuffer::from_f64_as(dt, &[1], &[v]).bits_at(0) as u16;
            bits.to_le_bytes().to_vec()
        }
        other => panic!("typed test input must be a float, got {other:?}"),
    }
}

/// An exact comparable value of the stored `bits` as type `t`: `Ok(int)` or `Err(float)`.
fn value(bits: u128, t: ElementKind) -> Result<i128, f64> {
    match t {
        I8 => Ok(i128::from(bits as u8 as i8)),
        I16 => Ok(i128::from(bits as u16 as i16)),
        I32 => Ok(i128::from(bits as u32 as i32)),
        I64 => Ok(i128::from(bits as u64 as i64)),
        U8 => Ok(i128::from(bits as u8)),
        U16 => Ok(i128::from(bits as u16)),
        U32 => Ok(i128::from(bits as u32)),
        F32 | F32Strict => Err(f64::from(f32::from_bits(bits as u32))),
        F64 => Err(f64::from_bits(bits as u64)),
        // Half results compare by bit pattern; any NaN equals any NaN.
        F16 if bits & 0x7fff > 0x7c00 => Err(f64::NAN),
        Bf16 if bits & 0x7fff > 0x7f80 => Err(f64::NAN),
        F16 | Bf16 => Ok(bits as i128),
        other => panic!("typed test: unsupported {other:?}"),
    }
}

fn same(a: Result<i128, f64>, b: Result<i128, f64>) -> bool {
    match (a, b) {
        (Ok(x), Ok(y)) => x == y,
        (Err(x), Err(y)) => (x.is_nan() && y.is_nan()) || x.to_bits() == y.to_bits(),
        _ => false,
    }
}

/// Everything one case needs before it touches the device.
struct Prepared {
    op: OpDef,
    key: StructureKey,
    operands: Vec<OperandDesc>,
    kernel: GeneratedKernel,
    /// The input columns actually used (padded to an odd lane count).
    xs: Vec<Vec<f64>>,
}

fn prepare(c: &Case) -> Result<Prepared, String> {
    // An odd lane count keeps the planner on the scalar schedule.
    let mut xs = c.xs.clone();
    if xs[0].len().is_multiple_of(2) {
        for x in &mut xs {
            x.push(7.0);
        }
    }
    let n = xs[0].len() as i64;
    let n_in = xs.len() as u8;
    let mut op = OpDef::elementwise(&c.tag, n_in, &[c.dt], c.body.clone());
    if c.out != c.dt {
        op.out_dtype = Some(c.out);
    }
    let a = OperandDesc::new(1, &[n], &[1], c.dt, 256);
    let o = OperandDesc::new(1, &[n], &[1], c.out, 256);
    let mut operands = vec![a; usize::from(n_in)];
    operands.push(o);
    let category = if n_in == 1 {
        OpCategory::UnaryElementwise
    } else {
        OpCategory::BinaryElementwise
    };
    let key = structure_key(category, &operands, ArchSku::Sm89);
    let kernel =
        try_generate(&op, &key, &Cuda).map_err(|e| format!("{}: generate: {e:?}", c.tag))?;
    Ok(Prepared {
        op,
        key,
        operands,
        kernel,
        xs,
    })
}

fn load_kernel(
    ctx: &Context,
    cc: &NvrtcCompiler,
    tag: &str,
    k: &GeneratedKernel,
) -> Result<(Module, String), String> {
    let ptx = cc
        .compile(&k.source, &k.name, 5000)
        .map_err(|e| format!("{tag}: nvrtc: {e}\n{}", k.source))?;
    let ptx = String::from_utf8(ptx).map_err(|e| format!("{tag}: ptx utf8: {e}"))?;
    let module = Module::load_ptx(ctx, &ptx).map_err(|e| format!("{tag}: load: {e:?}"))?;
    Ok((module, k.name.clone()))
}

/// Launch the generated scalar kernel `(const T* in0.., OT* out, long long n)`.
fn launch_kernel(
    func: &Function,
    stream: &Stream,
    ins: &[DeviceBuffer<u8>],
    out: &DeviceBuffer<u8>,
    n: i64,
) -> Result<(), String> {
    let block = 256u32;
    let grid = (n as u32).div_ceil(block);
    let in_ptrs: Vec<_> = ins.iter().map(DeviceBuffer::as_raw).collect();
    let out_ptr = out.as_raw();
    // SAFETY: the kernel's signature is (const T* in0.., OT* out, long long n); the arguments
    // are pushed in that order with those types, every buffer outlives the launch (the caller
    // synchronizes the stream before dropping them), and `n` is the element count of each.
    unsafe {
        let mut l = func
            .launch()
            .grid((grid, 1, 1))
            .block((block, 1, 1))
            .stream(stream);
        for p in &in_ptrs {
            l = l.arg(p);
        }
        l.arg(&out_ptr)
            .arg(&n)
            .launch()
            .map_err(|e| format!("launch: {e:?}"))
    }
}

/// Run the prepared kernel on the device and return the raw output bytes.
fn run_on_device(
    ctx: &Context,
    stream: &Stream,
    cc: &NvrtcCompiler,
    c: &Case,
    p: &Prepared,
) -> Result<Vec<u8>, String> {
    let (module, name) = load_kernel(ctx, cc, &c.tag, &p.kernel)?;
    let func = module
        .get_function(&name)
        .map_err(|e| format!("{}: function: {e:?}", c.tag))?;
    let n = p.xs[0].len();
    let d_in: Vec<DeviceBuffer<u8>> =
        p.xs.iter()
            .map(|col| {
                let bytes: Vec<u8> = col.iter().flat_map(|v| encode(*v, c.dt)).collect();
                DeviceBuffer::from_slice(ctx, &bytes).expect("upload")
            })
            .collect();
    let out_len = n * bytes_of(c.out);
    let d_out: DeviceBuffer<u8> = DeviceBuffer::zeros(ctx, out_len).expect("alloc out");
    launch_kernel(&func, stream, &d_in, &d_out, n as i64).map_err(|e| format!("{}: {e}", c.tag))?;
    stream
        .synchronize()
        .map_err(|e| format!("{}: sync: {e:?}", c.tag))?;
    let mut got = vec![0u8; out_len];
    d_out
        .copy_to_host(&mut got)
        .map_err(|e| format!("{}: download: {e:?}", c.tag))?;
    Ok(got)
}

/// The oracle's output for the prepared case.
fn oracle_output(c: &Case, p: &Prepared) -> TypedBuffer {
    let n = p.xs[0].len() as i64;
    let to_buf = |col: &Vec<f64>| {
        if c.dt == F32 || c.dt == F32Strict {
            let col32: Vec<f32> = col.iter().map(|v| *v as f32).collect();
            TypedBuffer::from_f32(&[n], &col32)
        } else if c.dt == F64 {
            TypedBuffer::from_f64(&[n], col)
        } else {
            TypedBuffer::from_f64_as(c.dt, &[n], col)
        }
    };
    let bufs: Vec<TypedBuffer> = p.xs.iter().map(to_buf).collect();
    let plan = build_plan(&p.op, &p.key);
    evaluate(&plan, &p.operands, &bufs, &[])
        .into_iter()
        .next()
        .expect("one output")
}

/// The little-endian `i`-th element of `bytes`, `w` bytes wide, as raw bits.
fn bits_of(bytes: &[u8], i: usize, w: usize) -> u128 {
    bytes[i * w..(i + 1) * w]
        .iter()
        .enumerate()
        .fold(0u128, |acc, (k, b)| acc | (u128::from(*b) << (8 * k)))
}

fn run_case(
    ctx: &Context,
    stream: &Stream,
    cc: &NvrtcCompiler,
    c: &Case,
) -> Result<Vec<String>, String> {
    let p = prepare(c)?;
    let got = run_on_device(ctx, stream, cc, c, &p)?;
    let want = oracle_output(c, &p);
    let w = bytes_of(c.out);
    let mut diffs = Vec::new();
    for i in 0..p.xs[0].len() {
        let (g, e) = (
            value(bits_of(&got, i, w), c.out),
            value(want.bits_at(i), c.out),
        );
        if !same(g, e) {
            let inputs: Vec<f64> = p.xs.iter().map(|col| col[i]).collect();
            diffs.push(format!(
                "  {}: x = {inputs:?} -> device {g:?}, oracle {e:?}",
                c.tag
            ));
        }
    }
    Ok(diffs)
}

fn run_cases(cases: Vec<Case>) {
    init().expect("driver init");
    let device = Device::get(0).expect("device 0");
    let ctx = Context::new(&device).expect("context");
    let stream = Stream::new(&ctx).expect("stream");
    let cc = NvrtcCompiler::new(ArchSku::Sm89.into()).expect("Sm89 is a well-formed cuda: target");
    let n_cases = cases.len();
    let mut report = Vec::new();
    for c in &cases {
        match run_case(&ctx, &stream, &cc, c) {
            Ok(d) => report.extend(d),
            Err(e) => report.push(format!("  ERROR {e}")),
        }
    }
    assert!(
        report.is_empty(),
        "CUDA Fma/Cast/Bitcast disagrees with the oracle in {} place(s) over {n_cases} cases:\n{}",
        report.len(),
        report.join("\n")
    );
}

/// Edge inputs for an f32 compute dtype (each is rounded to f32 on both sides).
const EDGE_VALUES: &[f64] = &[
    0.0,
    -0.0,
    0.5,
    -0.5,
    1.0,
    -1.0,
    1.5,
    -1.5,
    2.5,
    -2.5,
    3.99,
    -3.99,
    126.5,
    127.0,
    127.5,
    128.0,
    -128.0,
    -128.5,
    -129.0,
    254.5,
    255.0,
    255.5,
    256.0,
    -1.0e-3,
    32767.5,
    32768.0,
    -32768.0,
    -32769.0,
    65535.0,
    65535.5,
    65536.0,
    16777216.0,
    16777217.0,
    2147483520.0,
    2147483648.0,
    -2147483648.0,
    -2147483904.0,
    4294967040.0,
    4294967296.0,
    9_223_372_036_854_775_808.0,
    -9_223_372_036_854_775_808.0,
    1.8446744073709552e19,
    3.4028234663852886e38,
    -3.4028234663852886e38,
    1.0e-30,
    f64::INFINITY,
    f64::NEG_INFINITY,
    f64::NAN,
];

/// [`EDGE_VALUES`] plus the two f32 neighbours of one half.
fn edges() -> Vec<f64> {
    let mut v = EDGE_VALUES.to_vec();
    v.push(f64::from(f32::from_bits(0x3eff_ffff))); // 0.49999997
    v.push(f64::from(f32::from_bits(0x3f00_0001))); // 0.50000006
    v
}

const MODES: [(&str, RoundMode); 4] = [
    ("rn", RoundMode::NearestEven),
    ("rz", RoundMode::TowardZero),
    ("rm", RoundMode::TowardNegInf),
    ("rp", RoundMode::TowardPosInf),
];

fn case(tag: String, body: Expr, dt: ElementKind, out: ElementKind, xs: Vec<f64>) -> Case {
    Case {
        tag,
        body,
        dt,
        out,
        xs: vec![xs],
    }
}

#[test]
fn float_to_integer_casts_agree_with_the_oracle_in_every_rounding_mode() {
    let mut cases = Vec::new();
    for dt in [F32, F64] {
        for &t in &[I8, I16, I32, I64, U8, U16, U32] {
            for (name, mode) in MODES {
                cases.push(case(
                    format!("f2i_{dt:?}_{t:?}_{name}"),
                    input(0).cast(t, mode, Saturation::Clamp),
                    dt,
                    t,
                    edges(),
                ));
            }
        }
    }
    run_cases(cases);
}

#[test]
fn integer_to_integer_casts_wrap_and_clamp_like_the_oracle() {
    let mut cases = Vec::new();
    for &t in &[I8, I16, U8, U16, U32, I64] {
        for (name, sat) in [("wrap", Saturation::Wrap), ("clamp", Saturation::Clamp)] {
            // float -> i32 (saturating) -> t: the second cast is the int-to-int under test.
            let body = input(0)
                .cast(I32, RoundMode::TowardZero, Saturation::Clamp)
                .cast(t, RoundMode::NearestEven, sat);
            cases.push(case(format!("i2i_{t:?}_{name}"), body, F32, t, edges()));
        }
    }
    run_cases(cases);
}

#[test]
fn integer_to_float_casts_round_like_the_oracle() {
    let mut cases = Vec::new();
    for (via, vname) in [
        (I32, "i32"),
        (I64, "i64"),
        (U32, "u32"),
        (I8, "i8"),
        (U16, "u16"),
    ] {
        for &t in &[F32, F64] {
            for (name, mode) in MODES {
                let body = input(0)
                    .cast(via, RoundMode::TowardZero, Saturation::Clamp)
                    .cast(t, mode, Saturation::Wrap);
                cases.push(case(
                    format!("i2f_{vname}_{t:?}_{name}"),
                    body,
                    F32,
                    t,
                    edges(),
                ));
            }
        }
    }
    run_cases(cases);
}

#[test]
fn float_to_float_casts_round_and_clamp_like_the_oracle() {
    let mut xs = edges();
    xs.extend([
        1.0e300,
        -1.0e300,
        3.4028235677973366e38, // just above f32::MAX, rounds to f32::MAX under RNE
        3.4028235677973367e38, // halfway to the next binade, rounds to inf
        1.0 + 2.0f64.powi(-24), // a tie between two f32s
        1.0 + 3.0 * 2.0f64.powi(-25),
        1.0e-46, // below the smallest f32 subnormal
    ]);
    let mut cases = Vec::new();
    for (mname, mode) in MODES {
        for (name, sat) in [
            ("wrap", Saturation::Wrap),
            ("clampfinite", Saturation::ClampFinite),
        ] {
            cases.push(case(
                format!("f2f_f64_f32_{name}_{mname}"),
                input(0).cast(F32, mode, sat),
                F64,
                F32,
                xs.clone(),
            ));
        }
    }
    cases.push(case(
        "f2f_f32_f64".to_string(),
        input(0).cast(F64, RoundMode::NearestEven, Saturation::Wrap),
        F32,
        F64,
        edges(),
    ));
    run_cases(cases);
}

#[test]
fn bitcast_moves_bits_exactly() {
    let cases = vec![
        case(
            "bc_f32_i32".to_string(),
            input(0).bitcast(I32),
            F32,
            I32,
            edges(),
        ),
        case(
            "bc_f32_u32".to_string(),
            input(0).bitcast(U32),
            F32,
            U32,
            edges(),
        ),
        case(
            "bc_f64_i64".to_string(),
            input(0).bitcast(I64),
            F64,
            I64,
            edges(),
        ),
        case(
            "bc_roundtrip".to_string(),
            input(0).bitcast(U32).bitcast(F32),
            F32,
            F32,
            edges(),
        ),
        case(
            "bc_i32_to_u32_to_i32".to_string(),
            input(0)
                .cast(I32, RoundMode::TowardZero, Saturation::Clamp)
                .bitcast(U32),
            F32,
            U32,
            edges(),
        ),
    ];
    run_cases(cases);
}

#[test]
fn fma_has_one_rounding_in_f32_and_f64() {
    // a*b+c where the exact product is not representable, so mul-then-add and fused differ.
    let big = 1.0 + 2.0f64.powi(-12);
    let a = vec![
        big,
        -big,
        1.0 + 2.0f64.powi(-23),
        3.0,
        0.1,
        1.0e30,
        f64::NAN,
        f64::INFINITY,
        0.0,
    ];
    let b = vec![
        big,
        big,
        1.0 - 2.0f64.powi(-23),
        0.1,
        10.0,
        1.0e10,
        1.0,
        0.0,
        5.0,
    ];
    let mut cases = Vec::new();
    for dt in [F32, F64] {
        // fma(a, b, -(a*b rounded)) exposes the rounding error of the product.
        cases.push(Case {
            tag: format!("fma_{dt:?}"),
            body: input(0).fma(input(1), konst(-1.0)),
            dt,
            out: dt,
            xs: vec![a.clone(), b.clone()],
        });
        cases.push(Case {
            tag: format!("fma_cc_{dt:?}"),
            body: input(0).fma(input(1), input(0)),
            dt,
            out: dt,
            xs: vec![a.clone(), b.clone()],
        });
    }
    run_cases(cases);
}

fn numerics(round: RoundMode, ftz: bool, approx: bool) -> Numerics {
    Numerics {
        round,
        ftz,
        approx,
        ..Numerics::default()
    }
}

/// Operands that separate the rounding modes and both flush steps, as values of `dt`.
fn qualified_operands(dt: ElementKind) -> Vec<f64> {
    let mut v = vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        3.0,
        -3.0,
        0.1,
        -0.1,
        1.0 + 2.0f64.powi(-23),
        1.0 - 2.0f64.powi(-24),
        2.0f64.powi(100),
        2.0f64.powi(-100),
        2.0f64.powi(-30),
        f64::from(f32::MAX),
        -f64::from(f32::MAX),
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        // The smallest normal f32, and f32 subnormals of both signs.
        2.0f64.powi(-126),
        -(2.0f64.powi(-126)),
        2.0f64.powi(-130),
        -(2.0f64.powi(-130)),
        2.0f64.powi(-149),
    ];
    if dt == F64 {
        v.extend([f64::MAX, -f64::MAX, f64::MIN_POSITIVE, 2.0f64.powi(-1060)]);
    }
    v
}

/// Every combination of `arity` operands from `values`, one column per operand.
fn cross(values: &[f64], arity: usize) -> Vec<Vec<f64>> {
    // A third operand takes every fifth value, to keep the case small.
    let third: Vec<f64> = values.iter().copied().step_by(5).collect();
    let mut rows = vec![Vec::new()];
    for k in 0..arity {
        let pool = if k == 2 { third.as_slice() } else { values };
        rows = rows
            .iter()
            .flat_map(|r| {
                pool.iter().map(move |v| {
                    let mut r = r.clone();
                    r.push(*v);
                    r
                })
            })
            .collect();
    }
    (0..arity)
        .map(|k| rows.iter().map(|r| r[k]).collect())
        .collect()
}

fn directed_op(op: QualOp) -> Expr {
    match op {
        QualOp::Add => input(0) + input(1),
        QualOp::Sub => input(0) - input(1),
        QualOp::Mul => input(0) * input(1),
        QualOp::Div => input(0) / input(1),
        QualOp::Fma => input(0).fma(input(1), input(2)),
        QualOp::Sqrt => input(0).sqrt(),
        other => panic!("not a directed op: {other:?}"),
    }
}

const DIRECTED: [QualOp; 6] = [
    QualOp::Add,
    QualOp::Sub,
    QualOp::Mul,
    QualOp::Div,
    QualOp::Fma,
    QualOp::Sqrt,
];

fn directed_cases(dt: ElementKind, ftz: bool) -> Vec<Case> {
    let values = qualified_operands(dt);
    let mut cases = Vec::new();
    for op in DIRECTED {
        for (tag, mode) in MODES {
            cases.push(Case {
                tag: format!("q_{op:?}_{tag}_ftz{ftz}_{dt:?}"),
                body: directed_op(op).qualified(numerics(mode, ftz, false)),
                dt,
                out: dt,
                xs: cross(&values, op.arity()),
            });
        }
    }
    cases
}

#[test]
fn qualified_rounding_modes_match_the_oracle_in_f32_and_f64() {
    let mut cases = directed_cases(F32, false);
    cases.extend(directed_cases(F64, false));
    run_cases(cases);
}

/// f16 and bf16 operands, including each format's extremes and subnormals.
fn half_operands(dt: ElementKind) -> Vec<f64> {
    let mut v = vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        3.0,
        -3.0,
        0.1,
        -0.1,
        255.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ];
    if dt == F16 {
        // Largest finite, smallest normal, smallest subnormal, and one step above 1.
        v.extend([65504.0, -65504.0, 2.0f64.powi(-14), 2.0f64.powi(-24)]);
        v.extend([-(2.0f64.powi(-24)), 1.0 + 2.0f64.powi(-10)]);
    } else {
        let max = f64::from(f32::from_bits(0x7f7f_0000));
        v.extend([max, -max, 2.0f64.powi(-126), 2.0f64.powi(-133)]);
        v.extend([-(2.0f64.powi(-133)), 1.0 + 2.0f64.powi(-7)]);
    }
    v
}

#[test]
fn qualified_rounding_modes_match_the_oracle_in_f16_and_bf16() {
    let mut cases = Vec::new();
    for dt in [F16, Bf16] {
        let values = half_operands(dt);
        // A plan has no half `Fma`.
        for op in DIRECTED.into_iter().filter(|op| *op != QualOp::Fma) {
            for (tag, mode) in MODES {
                cases.push(Case {
                    tag: format!("q_{op:?}_{tag}_{dt:?}"),
                    body: directed_op(op).qualified(numerics(mode, false, false)),
                    dt,
                    out: dt,
                    xs: cross(&values, op.arity()),
                });
            }
        }
    }
    run_cases(cases);
}

#[test]
fn qualified_flush_to_zero_matches_the_oracle_in_f32() {
    run_cases(directed_cases(F32, true));
}

/// `approx` forms, and the unary operations under `ftz`, are held to the IR's bound
/// (`approx_within`) on its domain: normal operands (and `Cos` on `[-pi, pi]`).
#[test]
fn qualified_approx_and_unary_forms_stay_inside_the_bound() {
    use unpopped::numerics::approx_within;

    init().expect("driver init");
    let device = Device::get(0).expect("device 0");
    let ctx = Context::new(&device).expect("context");
    let stream = Stream::new(&ctx).expect("stream");
    let cc = NvrtcCompiler::new(ArchSku::Sm89.into()).expect("Sm89 is a well-formed cuda: target");

    // A logarithmic sweep of the whole normal range, plus points near the special cases.
    let mut wide: Vec<f64> = (-1260..1270)
        .map(|i| f64::from((f64::from(i) / 10.0).exp2() as f32))
        .collect();
    wide.extend([1.0 + 2.0f64.powi(-23), 1.0 - 2.0f64.powi(-24), 3.0, 0.1]);
    wide.retain(|v| (*v as f32).is_normal());
    // Exp2 has a normal result only for operands in [-126, 128).
    let exponents: Vec<f64> = (-1259..1279).map(|i| f64::from(i as f32 / 10.0)).collect();
    let angles: Vec<f64> = (-1000..=1000)
        .map(|i| f64::from(i as f32 * (std::f32::consts::PI / 1000.0)))
        .filter(|v| (*v as f32).is_normal())
        .collect();

    let mut report = Vec::new();
    let mut checked = 0usize;
    for ftz in [false, true] {
        for approx in [false, true] {
            if !ftz && !approx {
                continue;
            }
            for op in [
                QualOp::Sqrt,
                QualOp::Rsqrt,
                QualOp::Recip,
                QualOp::Exp2,
                QualOp::Log2,
                QualOp::Cos,
                QualOp::Div,
            ] {
                let (body, xs) = match op {
                    QualOp::Sqrt => (input(0).sqrt(), vec![wide.clone()]),
                    QualOp::Rsqrt => (input(0).unary(UnaryOp::Rsqrt), vec![wide.clone()]),
                    QualOp::Recip => (input(0).unary(UnaryOp::Recip), vec![wide.clone()]),
                    QualOp::Exp2 => (input(0).unary(UnaryOp::Exp2), vec![exponents.clone()]),
                    QualOp::Log2 => (input(0).unary(UnaryOp::Log2), vec![wide.clone()]),
                    QualOp::Cos => (input(0).unary(UnaryOp::Cos), vec![angles.clone()]),
                    QualOp::Div => {
                        let a: Vec<f64> = wide.iter().rev().copied().collect();
                        (input(0) / input(1), vec![a, wide.clone()])
                    }
                    other => panic!("not in this sweep: {other:?}"),
                };
                let c = Case {
                    tag: format!("q_{op:?}_ftz{ftz}_approx{approx}"),
                    body: body.qualified(numerics(RoundMode::NearestEven, ftz, approx)),
                    dt: F32,
                    out: F32,
                    xs,
                };
                let p = prepare(&c).expect("generate");
                let got = run_on_device(&ctx, &stream, &cc, &c, &p).expect("device");
                let want = oracle_output(&c, &p);
                for i in 0..p.xs[0].len() {
                    let g = f32::from_bits(bits_of(&got, i, 4) as u32);
                    let e = f32::from_bits(want.bits_at(i) as u32);
                    checked += usize::from(e.is_normal());
                    if !approx_within(op, g, e) {
                        let inputs: Vec<f64> = p.xs.iter().map(|col| col[i]).collect();
                        report.push(format!("  {}: x = {inputs:?} -> {g:e}, exact {e:e}", c.tag));
                    }
                }
            }
        }
    }
    // The control: a sweep that lands outside the domain would pass without checking anything.
    assert!(checked > 30_000, "only {checked} in-domain results");
    assert!(
        report.is_empty(),
        "{} of {checked} results are outside the approx bound, first 40:\n{}",
        report.len(),
        report
            .iter()
            .take(40)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}
