// SPDX-License-Identifier: MIT OR Apache-2.0
//! Census of the CUDA emitter's operator spellings against `baracuda-cuda-parse` (Unpopped ROADMAP I4, Leg A, the emitter side;
//! `recognizer_census.rs` is the parser side).
//!
//! Every `UnaryOp` and `BinaryOp` has one row saying what `lift(emit(op))` gives: the same tree, an equivalent expansion (pinned
//! exactly), text the parser does not read, or a decline by the backend. A row that stops matching reds, and so does an operator
//! with no row: the two `match`es below have no wildcard.

use baracuda_cuda_emit::Cuda;
use baracuda_cuda_parse::{cuda_binary_fn, cuda_unary_fn};
use unpopped::ir::{BinaryOp, UnaryOp};
use unpopped::lift::lift_elementwise;
use unpopped::{ScalarExpr, generate};
use unpopped_vocab::{ArchSku, ElementKind, OpCategory, OperandDesc, structure_key};

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
enum Outcome {
    /// The emitted text lifts back to the same tree.
    Same,
    /// It lifts to this expression, the op written out in other ops.
    Rewritten(&'static str),
    /// The backend prints it, and the parser does not read that text.
    DoesNotLift,
    /// The backend does not print it for an `f32` elementwise op.
    Declined,
}
use Outcome::{Declined, DoesNotLift, Rewritten, Same};

const UNARY: &[(UnaryOp, Outcome)] = &[
    (UnaryOp::Neg, Same),
    (UnaryOp::Abs, Same),
    (UnaryOp::Sqr, Rewritten("Mul(Input(0), Input(0))")),
    (UnaryOp::Sqrt, Same),
    (UnaryOp::Rsqrt, Same),
    (UnaryOp::Recip, Rewritten("Div(Const(1.0), Input(0))")),
    (UnaryOp::Exp, Same),
    (UnaryOp::Log, Same),
    (UnaryOp::Tanh, Same),
    (
        UnaryOp::Sigmoid,
        Rewritten("Div(Const(1.0), Add(Const(1.0), Unary(Exp, Unary(Neg, Input(0)))))"),
    ),
    (UnaryOp::Relu, DoesNotLift),
    (UnaryOp::Erf, DoesNotLift),
    (UnaryOp::Gelu, DoesNotLift),
    (
        UnaryOp::Silu,
        Rewritten(
            "Mul(Input(0), Div(Const(1.0), Add(Const(1.0), Unary(Exp, Unary(Neg, Input(0))))))",
        ),
    ),
    (UnaryOp::Sin, Same),
    (UnaryOp::Cos, Same),
    (UnaryOp::Floor, Same),
    (UnaryOp::Ceil, Same),
    (UnaryOp::Round, DoesNotLift),
    (UnaryOp::Sign, DoesNotLift),
    (UnaryOp::Step, DoesNotLift),
    (UnaryOp::Erfc, DoesNotLift),
    (UnaryOp::Trunc, Same),
    (UnaryOp::Exp2, Same),
    (UnaryOp::Expm1, DoesNotLift),
    (UnaryOp::Log2, DoesNotLift),
    (UnaryOp::Log10, DoesNotLift),
    (UnaryOp::Log1p, DoesNotLift),
    (UnaryOp::Sinh, DoesNotLift),
    (UnaryOp::Cosh, DoesNotLift),
    (UnaryOp::Tan, DoesNotLift),
    (UnaryOp::Asin, DoesNotLift),
    (UnaryOp::Acos, DoesNotLift),
    (UnaryOp::Atan, DoesNotLift),
    (UnaryOp::Asinh, DoesNotLift),
    (UnaryOp::Acosh, DoesNotLift),
    (UnaryOp::Atanh, DoesNotLift),
    (UnaryOp::Cbrt, DoesNotLift),
    (UnaryOp::Lgamma, DoesNotLift),
    (UnaryOp::Popc, Declined),
    (UnaryOp::Clz, Declined),
    (UnaryOp::Brev, Declined),
    (UnaryOp::Erfinv, Declined),
    (UnaryOp::Erfcinv, Declined),
    (UnaryOp::Erfcx, Declined),
    (UnaryOp::Normcdf, Declined),
    (UnaryOp::Normcdfinv, Declined),
    (UnaryOp::Tgamma, Declined),
    (UnaryOp::Sinpi, Declined),
    (UnaryOp::Cospi, Declined),
    (UnaryOp::J0, Declined),
    (UnaryOp::J1, Declined),
    (UnaryOp::Y0, Declined),
    (UnaryOp::Y1, Declined),
    (UnaryOp::CylBesselI0, Declined),
    (UnaryOp::CylBesselI1, Declined),
    (UnaryOp::RoundAway, Declined),
];

const BINARY: &[(BinaryOp, Outcome)] = &[
    (BinaryOp::Max, DoesNotLift),
    (BinaryOp::Min, DoesNotLift),
    (BinaryOp::Pow, Same),
    (
        BinaryOp::Rem,
        Rewritten("Sub(Input(0), Mul(Unary(Floor, Div(Input(0), Input(1))), Input(1)))"),
    ),
    (BinaryOp::Atan2, Same),
    (BinaryOp::Copysign, Same),
    (BinaryOp::Nextafter, DoesNotLift),
    (BinaryOp::FmaxIeee, Same),
    (BinaryOp::FminIeee, Same),
    (BinaryOp::RemTrunc, DoesNotLift),
    (BinaryOp::CmpEq, DoesNotLift),
    (BinaryOp::CmpNe, DoesNotLift),
    (BinaryOp::CmpLt, DoesNotLift),
    (BinaryOp::CmpLe, DoesNotLift),
    (BinaryOp::CmpGt, DoesNotLift),
    (BinaryOp::CmpGe, DoesNotLift),
    (BinaryOp::BitAnd, Declined),
    (BinaryOp::BitOr, Declined),
    (BinaryOp::BitXor, Declined),
    (BinaryOp::Shl, Declined),
    (BinaryOp::Shr, Declined),
    (BinaryOp::LogicalAnd, Declined),
    (BinaryOp::LogicalOr, Declined),
    (BinaryOp::LogicalXor, Declined),
    (BinaryOp::Hypot, Declined),
    (BinaryOp::Rhypot, Declined),
    (BinaryOp::Ldexp, Declined),
    (BinaryOp::RemIeee, Declined),
    (BinaryOp::Fdim, Declined),
    (BinaryOp::Jn, Declined),
    (BinaryOp::Yn, Declined),
];

/// Compile-time completeness: an operator added upstream does not compile until it has an arm here, and
/// `the_tables_hold_every_operator_once` then requires its row.
fn unary_index(op: UnaryOp) -> usize {
    match op {
        UnaryOp::Neg => 0,
        UnaryOp::Abs => 1,
        UnaryOp::Sqr => 2,
        UnaryOp::Sqrt => 3,
        UnaryOp::Rsqrt => 4,
        UnaryOp::Recip => 5,
        UnaryOp::Exp => 6,
        UnaryOp::Log => 7,
        UnaryOp::Tanh => 8,
        UnaryOp::Sigmoid => 9,
        UnaryOp::Relu => 10,
        UnaryOp::Erf => 11,
        UnaryOp::Gelu => 12,
        UnaryOp::Silu => 13,
        UnaryOp::Sin => 14,
        UnaryOp::Cos => 15,
        UnaryOp::Floor => 16,
        UnaryOp::Ceil => 17,
        UnaryOp::Round => 18,
        UnaryOp::Sign => 19,
        UnaryOp::Step => 20,
        UnaryOp::Erfc => 21,
        UnaryOp::Trunc => 22,
        UnaryOp::Exp2 => 23,
        UnaryOp::Expm1 => 24,
        UnaryOp::Log2 => 25,
        UnaryOp::Log10 => 26,
        UnaryOp::Log1p => 27,
        UnaryOp::Sinh => 28,
        UnaryOp::Cosh => 29,
        UnaryOp::Tan => 30,
        UnaryOp::Asin => 31,
        UnaryOp::Acos => 32,
        UnaryOp::Atan => 33,
        UnaryOp::Asinh => 34,
        UnaryOp::Acosh => 35,
        UnaryOp::Atanh => 36,
        UnaryOp::Cbrt => 37,
        UnaryOp::Lgamma => 38,
        UnaryOp::Popc => 39,
        UnaryOp::Clz => 40,
        UnaryOp::Brev => 41,
        UnaryOp::Erfinv => 42,
        UnaryOp::Erfcinv => 43,
        UnaryOp::Erfcx => 44,
        UnaryOp::Normcdf => 45,
        UnaryOp::Normcdfinv => 46,
        UnaryOp::Tgamma => 47,
        UnaryOp::Sinpi => 48,
        UnaryOp::Cospi => 49,
        UnaryOp::J0 => 50,
        UnaryOp::J1 => 51,
        UnaryOp::Y0 => 52,
        UnaryOp::Y1 => 53,
        UnaryOp::CylBesselI0 => 54,
        UnaryOp::CylBesselI1 => 55,
        UnaryOp::RoundAway => 56,
    }
}

fn binary_index(op: BinaryOp) -> usize {
    match op {
        BinaryOp::Max => 0,
        BinaryOp::Min => 1,
        BinaryOp::Pow => 2,
        BinaryOp::Rem => 3,
        BinaryOp::Atan2 => 4,
        BinaryOp::Copysign => 5,
        BinaryOp::Nextafter => 6,
        BinaryOp::FmaxIeee => 7,
        BinaryOp::FminIeee => 8,
        BinaryOp::RemTrunc => 9,
        BinaryOp::CmpEq => 10,
        BinaryOp::CmpNe => 11,
        BinaryOp::CmpLt => 12,
        BinaryOp::CmpLe => 13,
        BinaryOp::CmpGt => 14,
        BinaryOp::CmpGe => 15,
        BinaryOp::BitAnd => 16,
        BinaryOp::BitOr => 17,
        BinaryOp::BitXor => 18,
        BinaryOp::Shl => 19,
        BinaryOp::Shr => 20,
        BinaryOp::LogicalAnd => 21,
        BinaryOp::LogicalOr => 22,
        BinaryOp::LogicalXor => 23,
        BinaryOp::Hypot => 24,
        BinaryOp::Rhypot => 25,
        BinaryOp::Ldexp => 26,
        BinaryOp::RemIeee => 27,
        BinaryOp::Fdim => 28,
        BinaryOp::Jn => 29,
        BinaryOp::Yn => 30,
    }
}

const SRC: &str = "__global__ void k(const float* in0, const float* in1, float* out, long long n) {\n\
    long long i = blockIdx.x*blockDim.x + threadIdx.x;\n\
    long long step = gridDim.x*blockDim.x;\n\
    for (; i < n; i += step) { out[i] = fmaxf(in0[i], in1[i]); }\n}";

fn outcome(body: &ScalarExpr, n_inputs: u8) -> (Outcome, String) {
    let lift = |s: &str| {
        lift_elementwise(
            s,
            "census",
            &[ElementKind::F32],
            cuda_unary_fn,
            cuda_binary_fn,
        )
    };
    let mut op = lift(SRC).expect("the template lifts").op;
    op.body = body.clone();
    op.n_inputs = n_inputs.into();
    let a = OperandDesc::new(1, &[1 << 16], &[1], ElementKind::F32, 4);
    let cat = if n_inputs == 1 {
        OpCategory::UnaryElementwise
    } else {
        OpCategory::BinaryElementwise
    };
    let key = structure_key(cat, &vec![a; usize::from(n_inputs) + 1], ArchSku::Sm89);
    let emitted = std::panic::catch_unwind(|| generate(&op, &key, &Cuda).source);
    match emitted {
        Err(_) => (Declined, String::new()),
        Ok(src) => match lift(&src) {
            Ok(x) if x.op.body == *body => (Same, src),
            Ok(x) => {
                let got = format!("{:?}", x.op.body);
                // Leaked only to compare with a row's `&'static str`; a handful of short strings in a test.
                (Rewritten(String::leak(got)), src)
            }
            Err(_) => (DoesNotLift, src),
        },
    }
}

#[test]
fn every_unary_operator_emits_and_lifts_as_its_row_says() {
    for (op, want) in UNARY {
        let (got, src) = outcome(&ScalarExpr::Unary(*op, Box::new(ScalarExpr::Input(0))), 1);
        assert_eq!(got, *want, "{op:?}\n{src}");
    }
}

#[test]
fn every_binary_operator_emits_and_lifts_as_its_row_says() {
    for (op, want) in BINARY {
        let input = |i| Box::new(ScalarExpr::Input(i));
        let (got, src) = outcome(&ScalarExpr::Binary(*op, input(0), input(1)), 2);
        assert_eq!(got, *want, "{op:?}\n{src}");
    }
}

#[test]
fn the_tables_hold_every_operator_once() {
    for (i, (op, _)) in UNARY.iter().enumerate() {
        assert_eq!(unary_index(*op), i, "{op:?}");
    }
    for (i, (op, _)) in BINARY.iter().enumerate() {
        assert_eq!(binary_index(*op), i, "{op:?}");
    }
    assert_eq!(UNARY.len(), 57);
    assert_eq!(BINARY.len(), 31);
}
