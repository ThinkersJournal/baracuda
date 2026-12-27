// SPDX-License-Identifier: MIT OR Apache-2.0
//! The CUDA spellings of [`ScalarExpr::Fma`], [`ScalarExpr::Cast`] and
//! [`ScalarExpr::Bitcast`] (ROADMAP SA-43 / SA-44; unpopped 0.24.0).
//!
//! Each seam spells **exactly** the requested semantics or declines; none falls back to a
//! plain C cast or to `a * b + c`, which have a different rounding / saturation contract.
//!
//! - **Fma**: `__fmaf_rn` / `__fma_rn`, one rounding. f16 / bf16 decline (a half FMA
//!   through the float detour rounds twice).
//! - **Cast**: the CUDA conversion intrinsics, which take the rounding direction in
//!   their name (`_rn`/`_rz`/`_rd`/`_ru`). Float to integer saturates and maps NaN to 0
//!   (the PTX `cvt` contract, which is also the IR's), narrow integer targets clamp the
//!   32-bit result, and integer `Clamp` goes through an explicit `min`/`max`.
//! - **Bitcast**: the `__*_as_*` reinterpret intrinsics (no pointer cast, no aliasing).
//! - **Qualified** (ROADMAP SA-46): rounding mode, flush-to-zero and approximate forms, see
//!   `qualified_f32` / `qualified_f64` / `qualified_f16`.
//!
//! The semantics being matched are `unpopped::cast_ref`'s; the end-to-end check is the
//! device test `tests/typed_exprs.rs`, which compares against that oracle.
//!
//! [`ScalarExpr::Fma`]: unpopped::ir::ScalarExpr::Fma
//! [`ScalarExpr::Cast`]: unpopped::ir::ScalarExpr::Cast
//! [`ScalarExpr::Bitcast`]: unpopped::ir::ScalarExpr::Bitcast

use unpopped::backend::{Decline, DeclinedOp, LowerError, Spelling};
use unpopped::ir::{ArithOp, CastSpec, Numerics, QualOp, RoundMode, Saturation};
use unpopped::types::{int_range, is_cast_float, typed_bits};
use unpopped_vocab::ElementKind;

/// The CUDA C type of a value in the typed table, or `None` outside it.
pub(crate) fn type_name(t: ElementKind) -> Option<String> {
    Some(
        match t {
            ElementKind::F32 | ElementKind::F32Strict => "float",
            ElementKind::F64 => "double",
            ElementKind::I8 => "signed char",
            ElementKind::I16 => "short",
            ElementKind::I32 => "int",
            ElementKind::I64 => "long long",
            ElementKind::U8 => "unsigned char",
            ElementKind::U16 => "unsigned short",
            ElementKind::U32 => "unsigned int",
            _ => return None,
        }
        .to_string(),
    )
}

fn decline(op: DeclinedOp, why: String) -> Result<Spelling, LowerError> {
    Ok(Spelling::Declined(Decline::UnsupportedOp { op, why }))
}

/// An `f32` constant as a C `float` literal (`1.0f`, never the double `1.0`).
///
/// A suffix-less literal is a C `double`, so `tmp + 1.0` with a `float` `tmp` runs in
/// double and rounds to `float` once more on the store: a different result from the
/// `float` arithmetic the IR means (measured: about 14% of inputs of `g / (g + 1)` differ
/// by one ULP). The value is rounded to `f32` first, which is what `(float)v` does, and
/// printed with Rust's shortest round-trip form, so the C compiler reads back exactly
/// that `float`. NaN and infinities use the `float` macros; a finite `v` beyond the `f32`
/// range overflows to infinity, as the cast would.
pub(crate) fn const_f32(v: f64) -> Result<Spelling, LowerError> {
    let f = v as f32;
    Ok(Spelling::Spelled(if f.is_nan() {
        "NAN".to_string()
    } else if f.is_infinite() {
        if f > 0.0 { "INFINITY" } else { "-INFINITY" }.to_string()
    } else {
        format!("{f:?}f")
    }))
}

/// Whether a spelled operand is a bare numeric literal (`1.0`, `-0.5`, `1e-5`, `NAN`, ...).
fn is_bare_literal(s: &str) -> bool {
    let t = s.trim();
    matches!(t, "NAN" | "INFINITY" | "-INFINITY")
        || (!t.is_empty()
            && t.bytes()
                .next()
                .is_some_and(|b| b.is_ascii_digit() || b == b'-' || b == b'.')
            && t.trim_end_matches('f').parse::<f64>().is_ok())
}

/// `+ - * /` on native `__half` / `__nv_bfloat16` operands, declined when an operand is a bare
/// numeric literal.
///
/// A C literal beside a native half operand makes the operator ambiguous: NVRTC rejects
/// `__half + 1.0` with `more than one operator "+" matches these operands` (measured, CUDA
/// 13.3, f16 and bf16). Spelling the literal as a half would round every operation to half,
/// which is not the IR's meaning (compute in `f32`, round once at the store); that needs its own
/// ruling (board 311 R1.11). Until then the emitter refuses rather than emit source that cannot
/// compile, and the caller falls back. Operands that are not literals keep the plain infix form.
pub(crate) fn arith_half_native(op: ArithOp, a: String, b: String) -> Result<Spelling, LowerError> {
    if is_bare_literal(&a) || is_bare_literal(&b) {
        return decline(
            DeclinedOp::Arith(op),
            format!(
                "cuda backend: infix `{}` with a literal operand in an f16 / bf16 body is not                  spelled: a C literal beside a native half operand is an ambiguous operator, and                  a half-typed literal would round every operation to half; use an f32 body",
                op.c_operator()
            ),
        );
    }
    arith_default(op, a, b)
}

/// The plain C infix spelling (`(a + b)`), as unpopped's default.
pub(crate) fn arith_default(op: ArithOp, a: String, b: String) -> Result<Spelling, LowerError> {
    Ok(Spelling::Spelled(format!("({a} {} {b})", op.c_operator())))
}

/// Every other dtype keeps unpopped's default constant spelling (`const_lit`).
pub(crate) fn const_default(v: f64) -> Result<Spelling, LowerError> {
    Ok(Spelling::Spelled(unpopped::backend::const_lit(v)))
}

/// `a * b + c` with one rounding, f32.
pub(crate) fn fma_f32(a: String, b: String, c: String) -> Result<Spelling, LowerError> {
    Ok(Spelling::Spelled(format!("__fmaf_rn({a}, {b}, {c})")))
}

/// `a * b + c` with one rounding, f64.
pub(crate) fn fma_f64(a: String, b: String, c: String) -> Result<Spelling, LowerError> {
    Ok(Spelling::Spelled(format!("__fma_rn({a}, {b}, {c})")))
}

/// Every other compute dtype declines: spelling a half FMA as float math and narrowing
/// rounds twice, and an integer compute dtype has no float FMA at all.
pub(crate) fn fma_decline(_a: String, _b: String, _c: String) -> Result<Spelling, LowerError> {
    decline(
        DeclinedOp::Fma,
        "cuda backend: Fma is spelled only at f32 / f32s (__fmaf_rn) and f64 (__fma_rn); a \
         half FMA through the float detour would round twice, so f16 / bf16 decline"
            .to_string(),
    )
}

/// A subnormal `float` replaced by a zero of the same sign (PTX `.ftz`); NaN, infinities,
/// zeros and normal values pass through.
fn flush_f32(x: &str) -> String {
    format!("([](float v) {{ return fabsf(v) < 1.17549435e-38f ? copysignf(0.0f, v) : v; }}({x}))")
}

/// A one-operand PTX fast instruction (`<op>.approx{.ftz}.f32`) as an expression.
fn ptx_approx_f32(op: &str, ftz: bool, x: &str) -> String {
    let ftz = if ftz { ".ftz" } else { "" };
    format!(
        "([](float v) {{ float r; asm(\"{op}.approx{ftz}.f32 %0, %1;\" : \"=f\"(r) : \"f\"(v)); \
         return r; }}({x}))"
    )
}

/// The decline for a qualifier combination this backend does not spell.
fn qualified_decline(why: String) -> Result<Spelling, LowerError> {
    decline(DeclinedOp::Qualified, why)
}

/// [`ScalarExpr::Qualified`] at f32 / f32s (ROADMAP SA-46).
///
/// - A rounding mode is the intrinsic that carries it (`__fadd_rd`, `__fsqrt_ru`, ...), which
///   nvcc never fuses with a neighbouring operation.
/// - `ftz` without `approx` is the IR's definition written out: flush each operand, operate,
///   flush the result.
/// - `approx` on `Sqrt`, `Rsqrt`, `Recip`, `Exp2` and `Log2` is the PTX fast instruction
///   (`.approx.ftz.f32` with `ftz`), and `__cosf` on `Cos`. `Div` stays the exact `__fdiv_rn`
///   (allowed: `approx` is a licence): `div.approx.f32` is documented only for divisors up to
///   2^126, which does not cover the IR's domain.
///
/// [`ScalarExpr::Qualified`]: unpopped::ir::ScalarExpr::Qualified
pub(crate) fn qualified_f32(
    op: QualOp,
    args: Vec<String>,
    n: Numerics,
) -> Result<Spelling, LowerError> {
    let directed = n.round != RoundMode::NearestEven;
    let Some(r) = rsuf(n.round) else {
        return qualified_decline(format!(
            "cuda backend: {op:?} has no intrinsic for RoundMode::{:?}",
            n.round
        ));
    };
    if directed && (n.approx || !op.takes_directed_round()) {
        return qualified_decline(format!(
            "cuda backend: {op:?} takes no rounding mode here (RoundMode::{:?}, approx {})",
            n.round, n.approx
        ));
    }
    if args.len() != op.arity() {
        return qualified_decline(format!(
            "cuda backend: {op:?} takes {} operand(s), got {}",
            op.arity(),
            args.len()
        ));
    }
    if n.approx {
        let ptx = match op {
            QualOp::Sqrt => Some("sqrt"),
            QualOp::Rsqrt => Some("rsqrt"),
            QualOp::Recip => Some("rcp"),
            QualOp::Exp2 => Some("ex2"),
            QualOp::Log2 => Some("lg2"),
            QualOp::Div | QualOp::Cos | QualOp::Sin | QualOp::Tan => None,
            QualOp::Add | QualOp::Sub | QualOp::Mul | QualOp::Fma => {
                return qualified_decline(format!("cuda backend: {op:?} has no approximate form"));
            }
        };
        if let Some(ptx) = ptx {
            return Ok(Spelling::Spelled(ptx_approx_f32(ptx, n.ftz, &args[0])));
        }
    }
    let a: Vec<String> = if n.ftz {
        args.iter().map(|x| flush_f32(x)).collect()
    } else {
        args
    };
    let call = match op {
        QualOp::Add => format!("__fadd_{r}({}, {})", a[0], a[1]),
        QualOp::Sub => format!("__fsub_{r}({}, {})", a[0], a[1]),
        QualOp::Mul => format!("__fmul_{r}({}, {})", a[0], a[1]),
        QualOp::Div => format!("__fdiv_{r}({}, {})", a[0], a[1]),
        QualOp::Fma => format!("__fmaf_{r}({}, {}, {})", a[0], a[1], a[2]),
        QualOp::Sqrt => format!("__fsqrt_{r}({})", a[0]),
        QualOp::Rsqrt => format!("rsqrtf({})", a[0]),
        QualOp::Recip => format!("__frcp_rn({})", a[0]),
        QualOp::Exp2 => format!("exp2f({})", a[0]),
        QualOp::Log2 => format!("log2f({})", a[0]),
        QualOp::Cos if n.approx => format!("__cosf({})", a[0]),
        QualOp::Cos => format!("cosf({})", a[0]),
        QualOp::Sin if n.approx => format!("__sinf({})", a[0]),
        QualOp::Sin => format!("sinf({})", a[0]),
        QualOp::Tan if n.approx => format!("__tanf({})", a[0]),
        QualOp::Tan => format!("tanf({})", a[0]),
    };
    Ok(Spelling::Spelled(if n.ftz {
        flush_f32(&call)
    } else {
        call
    }))
}

/// [`ScalarExpr::Qualified`] at f64: a rounding mode only (`__dadd_rd`, ...). f64 has no
/// flush-to-zero or approximate form.
///
/// [`ScalarExpr::Qualified`]: unpopped::ir::ScalarExpr::Qualified
pub(crate) fn qualified_f64(
    op: QualOp,
    args: Vec<String>,
    n: Numerics,
) -> Result<Spelling, LowerError> {
    let Some(r) = rsuf(n.round) else {
        return qualified_decline(format!(
            "cuda backend: {op:?} has no intrinsic for RoundMode::{:?}",
            n.round
        ));
    };
    if n.ftz || n.approx || args.len() != op.arity() {
        return qualified_decline(format!(
            "cuda backend: at f64 a qualifier is a rounding mode only ({op:?}, ftz {}, approx {})",
            n.ftz, n.approx
        ));
    }
    let a = args;
    let call = match op {
        QualOp::Add => format!("__dadd_{r}({}, {})", a[0], a[1]),
        QualOp::Sub => format!("__dsub_{r}({}, {})", a[0], a[1]),
        QualOp::Mul => format!("__dmul_{r}({}, {})", a[0], a[1]),
        QualOp::Div => format!("__ddiv_{r}({}, {})", a[0], a[1]),
        QualOp::Fma => format!("__fma_{r}({}, {}, {})", a[0], a[1], a[2]),
        QualOp::Sqrt => format!("__dsqrt_{r}({})", a[0]),
        QualOp::Rsqrt
        | QualOp::Recip
        | QualOp::Exp2
        | QualOp::Log2
        | QualOp::Cos
        | QualOp::Sin
        | QualOp::Tan => {
            return qualified_decline(format!(
                "cuda backend: {op:?} takes no rounding mode at f64"
            ));
        }
    };
    Ok(Spelling::Spelled(call))
}

/// [`ScalarExpr::Qualified`] on native `__half` operands: a rounding mode only.
///
/// [`ScalarExpr::Qualified`]: unpopped::ir::ScalarExpr::Qualified
pub(crate) fn qualified_f16(
    op: QualOp,
    args: Vec<String>,
    n: Numerics,
) -> Result<Spelling, LowerError> {
    qualified_half(op, args, n, "__half2float", "__float2half")
}

/// [`qualified_f16`] for `__nv_bfloat16` operands.
pub(crate) fn qualified_bf16(
    op: QualOp,
    args: Vec<String>,
    n: Numerics,
) -> Result<Spelling, LowerError> {
    qualified_half(op, args, n, "__bfloat162float", "__float2bfloat16")
}

/// The operation in `f32` under the rounding mode, then converted under the same mode. For a
/// directed mode the two roundings equal one, because every half value is an `f32` value; for
/// nearest-even `f32` is wide enough that the second rounding changes nothing for these five
/// operations. `Fma` has no such guarantee and is declined.
fn qualified_half(
    op: QualOp,
    args: Vec<String>,
    n: Numerics,
    widen: &str,
    narrow: &str,
) -> Result<Spelling, LowerError> {
    let Some(r) = rsuf(n.round) else {
        return qualified_decline(format!(
            "cuda backend: {op:?} has no intrinsic for RoundMode::{:?}",
            n.round
        ));
    };
    if n.ftz || n.approx || args.len() != op.arity() {
        return qualified_decline(format!(
            "cuda backend: at half compute a qualifier is a rounding mode only \
             ({op:?}, ftz {}, approx {})",
            n.ftz, n.approx
        ));
    }
    let a: Vec<String> = args.iter().map(|x| format!("{widen}({x})")).collect();
    let call = match op {
        QualOp::Add => format!("__fadd_{r}({}, {})", a[0], a[1]),
        QualOp::Sub => format!("__fsub_{r}({}, {})", a[0], a[1]),
        QualOp::Mul => format!("__fmul_{r}({}, {})", a[0], a[1]),
        QualOp::Div => format!("__fdiv_{r}({}, {})", a[0], a[1]),
        QualOp::Sqrt => format!("__fsqrt_{r}({})", a[0]),
        QualOp::Fma
        | QualOp::Rsqrt
        | QualOp::Recip
        | QualOp::Exp2
        | QualOp::Log2
        | QualOp::Cos
        | QualOp::Sin
        | QualOp::Tan => {
            return qualified_decline(format!(
                "cuda backend: {op:?} takes no rounding mode at half compute"
            ));
        }
    };
    Ok(Spelling::Spelled(format!("{narrow}_{r}({call})")))
}

/// Every other compute dtype declines a qualifier; it is never dropped.
pub(crate) fn qualified_other(
    op: QualOp,
    _args: Vec<String>,
    n: Numerics,
) -> Result<Spelling, LowerError> {
    qualified_decline(format!(
        "cuda backend: Qualified {op:?} ({:?}, ftz {}, approx {}) is spelled at f32 / f32s, f64 \
         and native f16 / bf16 only (ROADMAP SA-46)",
        n.round, n.ftz, n.approx
    ))
}

/// The rounding suffix of a CUDA conversion intrinsic.
fn rsuf(r: RoundMode) -> Option<&'static str> {
    Some(match r {
        RoundMode::NearestEven => "rn",
        RoundMode::TowardZero => "rz",
        RoundMode::TowardNegInf => "rd",
        RoundMode::TowardPosInf => "ru",
        _ => return None,
    })
}

/// A signed 64-bit literal that is also valid for `i64::MIN` in CUDA C.
fn ll(v: i128) -> String {
    if v == i128::from(i64::MIN) {
        "(-9223372036854775807LL - 1)".to_string()
    } else {
        format!("{v}LL")
    }
}

/// The largest finite f32 as a double literal.
const F32_MAX: &str = "3.4028234663852886e+38";

/// Spell `Cast(x)` from `from` per `spec`, or decline.
pub(crate) fn cast(x: String, from: ElementKind, spec: CastSpec) -> Result<Spelling, LowerError> {
    let to = spec.to;
    let (Some(_), Some(to_c)) = (type_name(from), type_name(to)) else {
        return decline(
            DeclinedOp::Cast,
            format!("cuda backend: no CUDA type for the Cast {from:?} -> {to:?}"),
        );
    };
    let Some(r) = rsuf(spec.round) else {
        return decline(
            DeclinedOp::Cast,
            format!(
                "cuda backend: no CUDA spelling for the rounding mode {:?}",
                spec.round
            ),
        );
    };
    let spelled = match (is_cast_float(from), is_cast_float(to)) {
        (true, true) => float_to_float(&x, from, to, spec.sat, r),
        (true, false) => float_to_int(&x, from, to, r),
        (false, true) => int_to_float(&x, from, to, r),
        (false, false) => int_to_int(&x, to, &to_c, spec.sat),
    };
    Ok(Spelling::Spelled(spelled))
}

fn float_to_float(x: &str, from: ElementKind, to: ElementKind, sat: Saturation, r: &str) -> String {
    let narrowing = typed_bits(from) > typed_bits(to);
    if narrowing {
        // f64 -> f32. ClampFinite clamps in double BEFORE narrowing, so an overflowing
        // or infinite input lands on the largest finite f32 and a directed round-up
        // cannot reach infinity; NaN passes through.
        let arg = if sat == Saturation::ClampFinite {
            format!("(({x}) != ({x}) ? ({x}) : fmin(fmax(({x}), -{F32_MAX}), {F32_MAX}))")
        } else {
            x.to_string()
        };
        format!("__double2float_{r}({arg})")
    } else if typed_bits(from) < typed_bits(to) {
        // f32 -> f64 is exact: every rounding mode agrees.
        format!("((double)({x}))")
    } else {
        // f32 <-> f32s: same bits.
        format!("({x})")
    }
}

fn float_to_int(x: &str, from: ElementKind, to: ElementKind, r: &str) -> String {
    let f = if from == ElementKind::F64 {
        "__double2"
    } else {
        "__float2"
    };
    let (lo, hi) = int_range(to).expect("table checked");
    let conv = match to {
        ElementKind::I64 => format!("{f}ll_{r}({x})"),
        ElementKind::U32 => format!("{f}uint_{r}({x})"),
        ElementKind::I32 => format!("{f}int_{r}({x})"),
        // 8 / 16-bit targets: the 32-bit conversion saturates, then the result is clamped
        // into the narrow range.
        _ => {
            let to_c = type_name(to).expect("table checked");
            return nan_to_zero(
                x,
                from,
                to,
                format!("(({to_c})min({hi}, max({lo}, {f}int_{r}({x}))))"),
            );
        }
    };
    nan_to_zero(x, from, to, conv)
}

/// The IR defines float-to-integer as saturating with NaN mapping to 0. The f32 -> 32-bit-or-
/// narrower intrinsics already return 0 for NaN; the 64-bit and double-source ones return
/// the type's minimum (measured on sm_89 against the oracle), so those get an explicit guard.
fn nan_to_zero(x: &str, from: ElementKind, to: ElementKind, conv: String) -> String {
    if from == ElementKind::F64 || to == ElementKind::I64 {
        format!("(({x}) != ({x}) ? 0 : {conv})")
    } else {
        conv
    }
}

fn int_to_float(x: &str, from: ElementKind, to: ElementKind, r: &str) -> String {
    let f64_out = to == ElementKind::F64;
    match from {
        ElementKind::I64 if f64_out => format!("__ll2double_{r}({x})"),
        ElementKind::I64 => format!("__ll2float_{r}({x})"),
        ElementKind::U32 if f64_out => format!("__uint2double_rn((unsigned int)({x}))"),
        ElementKind::U32 => format!("__uint2float_{r}((unsigned int)({x}))"),
        // i8 / i16 / i32 / u8 / u16 all fit an int exactly.
        _ if f64_out => format!("__int2double_rn((int)({x}))"),
        _ => format!("__int2float_{r}((int)({x}))"),
    }
}

fn int_to_int(x: &str, to: ElementKind, to_c: &str, sat: Saturation) -> String {
    match sat {
        Saturation::Clamp => {
            let (lo, hi) = int_range(to).expect("table checked");
            format!(
                "(({to_c})min((long long){}, max((long long){}, (long long)({x}))))",
                ll(hi),
                ll(lo)
            )
        }
        // Two's-complement truncation: nvcc / NVRTC wrap an out-of-range conversion.
        _ => format!("(({to_c})({x}))"),
    }
}

/// Spell `Bitcast(x)` from `from` to `to`, or decline.
pub(crate) fn bitcast(
    x: String,
    from: ElementKind,
    to: ElementKind,
) -> Result<Spelling, LowerError> {
    use ElementKind as E;
    let spelled = match (from, to) {
        (a, b) if a == b => format!("({x})"),
        (E::F32 | E::F32Strict, E::F32 | E::F32Strict) => format!("({x})"),
        (E::F32 | E::F32Strict, E::I32) => format!("__float_as_int({x})"),
        (E::F32 | E::F32Strict, E::U32) => format!("__float_as_uint({x})"),
        (E::I32, E::F32 | E::F32Strict) => format!("__int_as_float({x})"),
        (E::U32, E::F32 | E::F32Strict) => format!("__uint_as_float({x})"),
        (E::F64, E::I64) => format!("__double_as_longlong({x})"),
        (E::I64, E::F64) => format!("__longlong_as_double({x})"),
        // Same-width integers: a conversion that preserves the bit pattern.
        (E::I8, E::U8)
        | (E::U8, E::I8)
        | (E::I16, E::U16)
        | (E::U16, E::I16)
        | (E::I32, E::U32)
        | (E::U32, E::I32) => {
            let to_c = type_name(to).expect("table checked");
            format!("(({to_c})({x}))")
        }
        _ => {
            return decline(
                DeclinedOp::Bitcast,
                format!("cuda backend: no CUDA spelling for the Bitcast {from:?} -> {to:?}"),
            );
        }
    };
    Ok(Spelling::Spelled(spelled))
}

#[cfg(test)]
mod const_tests {
    use super::*;

    fn spelled(v: f64) -> String {
        match const_f32(v).unwrap() {
            Spelling::Spelled(s) => s,
            other => panic!("const_f32({v}) declined: {other:?}"),
        }
    }

    #[test]
    fn f32_constants_carry_the_float_suffix_and_round_trip() {
        for v in [
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.1,
            0.5,
            1e-5,
            7.5,
            9.25,
            1e10,
            3.0e38,
            1e-45,
            16_777_217.0,
        ] {
            let s = spelled(v);
            let body = s
                .strip_suffix('f')
                .unwrap_or_else(|| panic!("`{s}` has no float suffix"));
            // The C compiler reads `body` as the nearest float; Rust's parser does the same.
            let back: f32 = body.parse().unwrap();
            assert_eq!(back.to_bits(), (v as f32).to_bits(), "{v} -> {s}");
        }
        assert_eq!(spelled(1.0), "1.0f");
    }

    #[test]
    fn non_finite_and_overflowing_constants_use_the_float_macros() {
        assert_eq!(spelled(f64::NAN), "NAN");
        assert_eq!(spelled(f64::INFINITY), "INFINITY");
        assert_eq!(spelled(f64::NEG_INFINITY), "-INFINITY");
        // Beyond f32 range: `(float)v` is infinity, so the literal must be too.
        assert_eq!(spelled(1e39), "INFINITY");
        assert_eq!(spelled(-1e39), "-INFINITY");
    }

    #[test]
    fn the_default_spelling_is_still_the_double_literal() {
        assert!(matches!(const_default(1.0).unwrap(), Spelling::Spelled(s) if s == "1.0"));
    }
}

// ---- Total integer operations (ROADMAP E16, `docs/int-div-shift-semantics.md` in unpopped) ----
//
// At `I32` / `I64` / `U32` / `U64` a division, a shift and the wrapping arithmetic have ONE defined
// result on every backend: a zero divisor and `MIN / -1` give the dividend, and a shift count is
// read as unsigned bits modulo the width. C leaves each of those undefined, so they are spelled
// here and nowhere else. Each guarded form is a C++ lambda applied to the operands, so an operand
// text is written once however deep the expression nests (no re-inlined subexpressions).

/// The C types and the width of a dtype the total rules cover.
struct TotalInt {
    /// The type itself (`int`).
    ty: &'static str,
    /// Its unsigned twin (`unsigned int`), which carries the wrapping arithmetic and the shifts.
    uty: &'static str,
    /// The width in bits: the shift count is taken modulo this.
    bits: u32,
    signed: bool,
    /// The most negative value as a literal that is not itself out of range (`-2147483647 - 1`).
    min: &'static str,
    /// An unsigned literal suffix for a value of the unsigned twin.
    usuffix: &'static str,
}

fn total_int(t: ElementKind) -> Option<TotalInt> {
    Some(match t {
        ElementKind::I32 => TotalInt {
            ty: "int",
            uty: "unsigned int",
            bits: 32,
            signed: true,
            min: "(-2147483647 - 1)",
            usuffix: "u",
        },
        ElementKind::I64 => TotalInt {
            ty: "long long",
            uty: "unsigned long long",
            bits: 64,
            signed: true,
            min: "(-9223372036854775807ll - 1)",
            usuffix: "ull",
        },
        ElementKind::U32 => TotalInt {
            ty: "unsigned int",
            uty: "unsigned int",
            bits: 32,
            signed: false,
            min: "0u",
            usuffix: "u",
        },
        ElementKind::U64 => TotalInt {
            ty: "unsigned long long",
            uty: "unsigned long long",
            bits: 64,
            signed: false,
            min: "0ull",
            usuffix: "ull",
        },
        _ => return None,
    })
}

fn int_decline(t: ElementKind, what: &str) -> Result<Spelling, LowerError> {
    decline(
        DeclinedOp::Integer,
        format!("cuda backend: {what} is spelled at I32 / I64 / U32 / U64 only, not {t:?}"),
    )
}

/// The total `a / b` at `t`, and with `wrap` the two's-complement `a + b`, `a - b`, `a * b` (spelled through the
/// unsigned twin). Without `wrap` the three are the plain infix the pinned elementwise kernels already use.
pub(crate) fn int_arith(
    t: ElementKind,
    wrap: bool,
    op: ArithOp,
    a: String,
    b: String,
) -> Result<Spelling, LowerError> {
    let Some(i) = total_int(t) else {
        return int_decline(t, "integer arithmetic");
    };
    let (ty, uty) = (i.ty, i.uty);
    Ok(Spelling::Spelled(match op {
        // Two's complement wrap: through the unsigned twin, where overflow is defined.
        ArithOp::Add | ArithOp::Sub | ArithOp::Mul if i.signed && wrap => {
            format!("(({ty})(({uty})({a}) {} ({uty})({b})))", op.c_operator())
        }
        // The plain infix, byte for byte what `arith_default` spells (the pinned kernels).
        ArithOp::Add | ArithOp::Sub | ArithOp::Mul => {
            format!("({a} {} {b})", op.c_operator())
        }
        ArithOp::Div if i.signed => format!(
            "[]({ty} a_, {ty} b_) -> {ty} {{ return b_ == 0 ? a_ : \
             ((a_ == {min} && b_ == -1) ? a_ : a_ / b_); }}({a}, {b})",
            min = i.min
        ),
        ArithOp::Div => format!(
            "[]({ty} a_, {ty} b_) -> {ty} {{ return b_ == 0{u} ? a_ : a_ / b_; }}({a}, {b})",
            u = i.usuffix
        ),
        _ => return int_decline(t, "this arithmetic"),
    }))
}

/// `a << b` and `a >> b` with the count read as unsigned bits modulo the width; `>>` is
/// arithmetic on a signed type and logical on an unsigned one.
pub(crate) fn int_shift(
    t: ElementKind,
    left: bool,
    a: String,
    b: String,
) -> Result<Spelling, LowerError> {
    let Some(i) = total_int(t) else {
        return int_decline(t, "a total shift");
    };
    let (ty, uty, mask) = (i.ty, i.uty, i.bits - 1);
    let count = format!("(({uty})({b}) & {mask}{})", i.usuffix);
    Ok(Spelling::Spelled(if left {
        format!("(({ty})(({uty})({a}) << {count}))")
    } else {
        format!("(({ty})({a}) >> {count})")
    }))
}

/// `Backend::const_int`: an exact integer constant at an integer type. The most negative value
/// is spelled `-(max) - 1`, since the literal `2147483648` is not an `int`.
pub(crate) fn const_int(v: i128, t: ElementKind) -> Result<Spelling, LowerError> {
    let Some((lo, hi)) = int_range(t) else {
        return int_decline(t, "an integer constant");
    };
    if v < lo || v > hi {
        return decline(
            DeclinedOp::Integer,
            format!("cuda backend: the constant {v} does not fit {t:?} ({lo}..={hi})"),
        );
    }
    Ok(Spelling::Spelled(match t {
        ElementKind::I32 if v == lo => "(-2147483647 - 1)".to_string(),
        ElementKind::I64 if v == lo => "(-9223372036854775807ll - 1)".to_string(),
        ElementKind::I32 => format!("({v})"),
        ElementKind::I64 => format!("({v}ll)"),
        ElementKind::U32 => format!("{v}u"),
        ElementKind::U64 => format!("{v}ull"),
        ElementKind::I8 => format!("((signed char)({v}))"),
        ElementKind::I16 => format!("((short)({v}))"),
        ElementKind::U8 => format!("((unsigned char){v})"),
        _ => format!("((unsigned short){v})"),
    }))
}

macro_rules! int_arith_fn {
    ($name:ident, $t:expr) => {
        pub(crate) fn $name(op: ArithOp, a: String, b: String) -> Result<Spelling, LowerError> {
            int_arith($t, false, op, a, b)
        }
    };
}
int_arith_fn!(arith_i32, ElementKind::I32);
int_arith_fn!(arith_i64, ElementKind::I64);
int_arith_fn!(arith_u32, ElementKind::U32);
int_arith_fn!(arith_u64, ElementKind::U64);

/// `Backend::int_op`: an integer operation whose operands are not the compute dtype. The
/// operations the total rules cover are spelled; the rest decline by name until they are adopted.
pub(crate) fn int_op(
    op: unpopped::backend::IntOp,
    t: ElementKind,
    mut operands: Vec<String>,
) -> Result<Spelling, LowerError> {
    use unpopped::backend::IntOp;
    if operands.len() != 2 {
        return int_decline(t, "an integer operation other than a binary one");
    }
    let b = operands.pop().unwrap_or_default();
    let a = operands.pop().unwrap_or_default();
    match op {
        IntOp::Add => int_arith(t, true, ArithOp::Add, a, b),
        IntOp::Sub => int_arith(t, true, ArithOp::Sub, a, b),
        IntOp::Mul => int_arith(t, true, ArithOp::Mul, a, b),
        IntOp::Div => int_arith(t, true, ArithOp::Div, a, b),
        IntOp::Shl => int_shift(t, true, a, b),
        IntOp::Shr => int_shift(t, false, a, b),
        _ => int_decline(t, "this integer operation"),
    }
}
