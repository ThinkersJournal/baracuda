// SPDX-License-Identifier: MIT OR Apache-2.0
//! Census of `baracuda-cuda-parse`'s call recognizers (Unpopped ROADMAP I4, Leg A).
//!
//! A recognizer rule with no round-trip fixture certifies nothing, so this file closes
//! the class instead of checking instances:
//!
//! - every name `cuda_unary_fn` / `cuda_binary_fn` accepts has a fixture below, and the
//!   accepted set is EXACTLY the fixture set (probed over every CUDA math spelling a
//!   hand-written kernel plausibly uses, so a rule added or dropped without a fixture
//!   reds here);
//! - each fixture lifts to the op its table row names, the lift is deterministic, and
//!   `lift(emit(lift(s))) == lift(s)` (structural, no GPU needed);
//! - the fast-math spellings that are deliberately refused stay refused.

use baracuda_cuda_emit::Cuda;
use baracuda_cuda_parse::{cuda_binary_fn, cuda_unary_fn};
use unpopped::ir::{BinaryOp, UnaryOp};
use unpopped::lift::lift_elementwise;
use unpopped::{ScalarExpr, generate};
use unpopped_vocab::{ArchSku, ElementKind, OpCategory, OperandDesc, structure_key};

const F32: &[ElementKind] = &[ElementKind::F32];

/// One row per accepted one-argument spelling.
const UNARY: &[(&str, UnaryOp)] = &[
    ("expf", UnaryOp::Exp),
    ("logf", UnaryOp::Log),
    ("sqrtf", UnaryOp::Sqrt),
    ("__fsqrt_rn", UnaryOp::Sqrt),
    ("rsqrtf", UnaryOp::Rsqrt),
    ("fabsf", UnaryOp::Abs),
    ("fabs", UnaryOp::Abs),
    ("abs", UnaryOp::Abs),
    ("tanhf", UnaryOp::Tanh),
    ("sinf", UnaryOp::Sin),
    ("cosf", UnaryOp::Cos),
    ("floorf", UnaryOp::Floor),
    ("ceilf", UnaryOp::Ceil),
    ("truncf", UnaryOp::Trunc),
    ("exp2f", UnaryOp::Exp2),
];

/// One row per accepted two-argument spelling.
const BINARY: &[(&str, BinaryOp)] = &[
    ("fmaxf", BinaryOp::FmaxIeee),
    ("fmax", BinaryOp::FmaxIeee),
    ("fminf", BinaryOp::FminIeee),
    ("fmin", BinaryOp::FminIeee),
    ("pow", BinaryOp::Pow),
    ("powf", BinaryOp::Pow),
    ("atan2f", BinaryOp::Atan2),
    ("copysignf", BinaryOp::Copysign),
];

/// Every spelling the probe offers to both tables: the accepted ones plus the CUDA math
/// names a kernel author might write. The accepted set must equal the fixture tables.
const PROBE: &[&str] = &[
    "expf",
    "exp",
    "__expf",
    "exp2f",
    "exp2",
    "exp10f",
    "expm1f",
    "logf",
    "log",
    "__logf",
    "log2f",
    "log10f",
    "log1pf",
    "sqrtf",
    "sqrt",
    "__fsqrt_rn",
    "__fsqrt_rz",
    "rsqrtf",
    "rsqrt",
    "__frsqrt_rn",
    "cbrtf",
    "fabsf",
    "fabs",
    "abs",
    "tanhf",
    "tanh",
    "sinf",
    "sin",
    "__sinf",
    "cosf",
    "cos",
    "__cosf",
    "tanf",
    "tan",
    "__tanf",
    "asinf",
    "acosf",
    "atanf",
    "sinhf",
    "coshf",
    "asinhf",
    "acoshf",
    "atanhf",
    "erff",
    "erfcf",
    "tgammaf",
    "lgammaf",
    "floorf",
    "floor",
    "ceilf",
    "ceil",
    "truncf",
    "trunc",
    "roundf",
    "rintf",
    "nearbyintf",
    "fmaxf",
    "fmax",
    "fminf",
    "fmin",
    "pow",
    "powf",
    "__powf",
    "atan2f",
    "atan2",
    "copysignf",
    "copysign",
    "fmodf",
    "remainderf",
    "hypotf",
    "fdimf",
    "fmaf",
    "nextafterf",
    "ldexpf",
    "__fdividef",
    "__fadd_rn",
    "__fmul_rn",
    "min",
    "max",
    "fmaxf3",
    "",
];

fn key(n_inputs: usize) -> unpopped_vocab::StructureKey {
    let a = OperandDesc::new(1, &[1 << 16], &[1], ElementKind::F32, 4);
    let cat = if n_inputs == 1 {
        OpCategory::UnaryElementwise
    } else {
        OpCategory::BinaryElementwise
    };
    structure_key(cat, &vec![a; n_inputs + 1], ArchSku::Sm89)
}

fn kernel(call: &str) -> String {
    format!(
        "__global__ void k(const float* in0, const float* in1, float* out, long long n) {{\n\
         long long i = blockIdx.x*blockDim.x + threadIdx.x;\n\
         long long step = gridDim.x*blockDim.x;\n\
         for (; i < n; i += step) {{ out[i] = {call}; }}\n}}"
    )
}

/// Lift, check determinism, re-emit through `Cuda`, lift that, and require equality.
/// Returns the lifted body.
fn leg_a(call: &str, n_inputs: usize) -> ScalarExpr {
    let src = kernel(call);
    let lift = |s: &str| {
        lift_elementwise(s, "census", F32, cuda_unary_fn, cuda_binary_fn)
            .unwrap_or_else(|e| panic!("`{call}` did not lift: {e:?}"))
    };
    let first = lift(&src);
    assert_eq!(first.n_inputs as usize, n_inputs, "`{call}` input count");
    assert_eq!(
        first.op.body,
        lift(&src).op.body,
        "`{call}` lift not deterministic"
    );
    let emitted = generate(&first.op, &key(n_inputs), &Cuda);
    let again = lift(&emitted.source);
    assert_eq!(
        again.op.body, first.op.body,
        "`{call}`: emit→lift changed the IR\nsource:\n{}",
        emitted.source
    );
    first.op.body
}

#[test]
fn every_unary_recognizer_has_a_fixture_that_lifts_and_round_trips() {
    for (name, op) in UNARY {
        let body = leg_a(&format!("{name}(in0[i])"), 1);
        match body {
            ScalarExpr::Unary(got, a) => {
                assert_eq!(got, *op, "`{name}` lifted to the wrong op");
                assert!(matches!(*a, ScalarExpr::Input(0)), "`{name}` operand");
            }
            other => panic!("`{name}` did not lift to a Unary: {other:?}"),
        }
    }
}

#[test]
fn every_binary_recognizer_has_a_fixture_that_lifts_and_round_trips() {
    for (name, op) in BINARY {
        let body = leg_a(&format!("{name}(in0[i], in1[i])"), 2);
        match body {
            ScalarExpr::Binary(got, a, b) => {
                assert_eq!(got, *op, "`{name}` lifted to the wrong op");
                assert!(matches!(*a, ScalarExpr::Input(0)), "`{name}` lhs");
                assert!(matches!(*b, ScalarExpr::Input(1)), "`{name}` rhs");
            }
            other => panic!("`{name}` did not lift to a Binary: {other:?}"),
        }
    }
}

/// The census closes the class: what the recognizers accept is exactly the fixture set,
/// by name and by op, with the counts pinned so a silent addition is a visible edit.
#[test]
fn the_accepted_set_is_exactly_the_fixture_set() {
    assert_eq!(UNARY.len(), 15, "unary fixture rows");
    assert_eq!(BINARY.len(), 8, "binary fixture rows");
    for name in PROBE {
        let want_u = UNARY.iter().find(|(n, _)| n == name).map(|(_, o)| *o);
        let want_b = BINARY.iter().find(|(n, _)| n == name).map(|(_, o)| *o);
        assert_eq!(cuda_unary_fn(name), want_u, "unary recognizer for `{name}`");
        assert_eq!(
            cuda_binary_fn(name),
            want_b,
            "binary recognizer for `{name}`"
        );
    }
    // Control: the probe reaches every fixture row, so the loop above cannot pass
    // vacuously over a probe list that missed them.
    for (name, _) in UNARY {
        assert!(PROBE.contains(name), "probe lacks `{name}`");
    }
    for (name, _) in BINARY {
        assert!(PROBE.contains(name), "probe lacks `{name}`");
    }
}

/// The fast-math spellings change numerics, so lifting them would strip a choice
/// silently: they stay a refusal, and a kernel using one does not lift.
#[test]
fn fast_math_spellings_are_refused_not_lifted() {
    for name in ["__expf", "__logf", "__sinf", "__cosf", "__tanf"] {
        assert_eq!(cuda_unary_fn(name), None, "{name}");
        let src = kernel(&format!("{name}(in0[i])"));
        assert!(
            lift_elementwise(&src, "census", F32, cuda_unary_fn, cuda_binary_fn).is_err(),
            "`{name}` lifted"
        );
    }
    assert_eq!(cuda_binary_fn("__powf"), None);
    let src = kernel("__powf(in0[i], in1[i])");
    assert!(lift_elementwise(&src, "census", F32, cuda_unary_fn, cuda_binary_fn).is_err());
}
