// SPDX-License-Identifier: MIT OR Apache-2.0
//! Host check of the `Qualified` spellings (ROADMAP SA-46): each qualifier reaches the source,
//! and what is not spelled declines instead of lowering the unqualified operation. What the
//! spellings compute is checked on the device in `tests/typed_exprs.rs`.

use baracuda_cuda_emit::Cuda;
use unpopped::ir::{Expr, Numerics, OpDef, RoundMode, input};
use unpopped::try_generate;
use unpopped_vocab::{ArchSku, ElementKind, OpCategory, OperandDesc, structure_key};

fn source(body: Expr, n_in: u8, dt: ElementKind) -> Result<String, String> {
    let op = OpDef::elementwise("q", n_in, &[dt], body);
    let o = OperandDesc::new(1, &[7], &[1], dt, 256);
    let operands = vec![o; usize::from(n_in) + 1];
    let category = if n_in == 1 {
        OpCategory::UnaryElementwise
    } else {
        OpCategory::BinaryElementwise
    };
    let key = structure_key(category, &operands, ArchSku::Sm89);
    try_generate(&op, &key, &Cuda)
        .map(|k| k.source)
        .map_err(|e| format!("{e:?}"))
}

fn q(round: RoundMode, ftz: bool, approx: bool) -> Numerics {
    Numerics {
        round,
        ftz,
        approx,
        ..Numerics::default()
    }
}

#[test]
fn a_rounding_mode_is_in_the_intrinsic_name() {
    for (mode, suffix) in [
        (RoundMode::NearestEven, "rn"),
        (RoundMode::TowardZero, "rz"),
        (RoundMode::TowardNegInf, "rd"),
        (RoundMode::TowardPosInf, "ru"),
    ] {
        let body = || (input(0) + input(1)).qualified(q(mode, false, false));
        let f = source(body(), 2, ElementKind::F32).expect("f32");
        assert!(f.contains(&format!("__fadd_{suffix}(")), "{f}");
        let d = source(body(), 2, ElementKind::F64).expect("f64");
        assert!(d.contains(&format!("__dadd_{suffix}(")), "{d}");
    }
}

#[test]
fn flush_to_zero_and_approx_reach_the_source() {
    let ftz = source(
        (input(0) * input(1)).qualified(q(RoundMode::NearestEven, true, false)),
        2,
        ElementKind::F32,
    )
    .expect("ftz");
    // Both operands and the result.
    assert_eq!(ftz.matches("1.17549435e-38f").count(), 3, "{ftz}");
    for (ftz, text) in [(false, "sqrt.approx.f32"), (true, "sqrt.approx.ftz.f32")] {
        let s = source(
            input(0)
                .sqrt()
                .qualified(q(RoundMode::NearestEven, ftz, true)),
            1,
            ElementKind::F32,
        )
        .expect("approx sqrt");
        assert!(s.contains(text), "{s}");
    }
}

#[test]
fn half_compute_rounds_in_the_operation_and_in_the_conversion() {
    for (dt, narrow) in [
        (ElementKind::F16, "__float2half"),
        (ElementKind::Bf16, "__float2bfloat16"),
    ] {
        for (mode, suffix) in [
            (RoundMode::NearestEven, "rn"),
            (RoundMode::TowardZero, "rz"),
            (RoundMode::TowardNegInf, "rd"),
            (RoundMode::TowardPosInf, "ru"),
        ] {
            let body = (input(0) + input(1)).qualified(q(mode, false, false));
            let s = source(body, 2, dt).expect("half");
            assert!(
                s.contains(&format!("{narrow}_{suffix}(__fadd_{suffix}(")),
                "{s}"
            );
        }
    }
}

#[test]
fn half_compute_never_drops_flush_to_zero_or_approx() {
    for n in [
        q(RoundMode::NearestEven, true, false),
        q(RoundMode::NearestEven, false, true),
    ] {
        let body = input(0).sqrt().qualified(n);
        source(body, 1, ElementKind::F16).expect_err("rounding mode only at f16");
    }
}
