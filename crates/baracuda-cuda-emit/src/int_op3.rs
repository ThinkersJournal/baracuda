// SPDX-License-Identifier: MIT OR Apache-2.0
//! `ScalarExpr::IntOp3` in a kernel body: each operation is its PTX instruction (PTX ISA 9.5), and the fused maximum and
//! minimum forms are CUDA's DPX intrinsics. The spelling is one expression, so the instruction sits in a lambda.

use unpopped::ir::{DpxOp, DpxType, IntOp3, PrmtMode};

/// The CUDA C expression for `op` over the operand expressions `a`, `b` and `c`; its value is an `unsigned int`.
pub(crate) fn spell(op: IntOp3, a: &str, b: &str, c: &str) -> String {
    let three = |inst: String| asm(&inst, ", %3", ", \"r\"(_c)", a, b, c);
    match op {
        IntOp3::Lop3(lut) => asm("lop3.b32", &format!(", %3, {lut}"), ", \"r\"(_c)", a, b, c),
        IntOp3::Prmt(mode) => {
            let mode = match mode {
                PrmtMode::Bytes => "",
                PrmtMode::F4e => ".f4e",
                PrmtMode::B4e => ".b4e",
                PrmtMode::Rc8 => ".rc8",
                PrmtMode::Ecl => ".ecl",
                PrmtMode::Ecr => ".ecr",
                PrmtMode::Rc16 => ".rc16",
            };
            three(format!("prmt.b32{mode}"))
        }
        IntOp3::FunnelShift { left, clamp } => {
            let dir = if left { "l" } else { "r" };
            let mode = if clamp { "clamp" } else { "wrap" };
            three(format!("shf.{dir}.{mode}.b32"))
        }
        IntOp3::PackSat { signed, bits } => {
            let to = if signed { "s" } else { "u" };
            // At 16 bits the two packed values fill the word, and the instruction takes no third operand.
            if bits == 16 {
                asm(&format!("cvt.pack.sat.{to}16.s32"), "", "", a, b, c)
            } else {
                three(format!("cvt.pack.sat.{to}{bits}.s32.b32"))
            }
        }
        IntOp3::Dp4a { a_signed, b_signed } => {
            let ty = |signed| if signed { "s32" } else { "u32" };
            three(format!("dp4a.{}.{}", ty(a_signed), ty(b_signed)))
        }
        IntOp3::Bfe { signed } => three(format!("bfe.{}", if signed { "s32" } else { "u32" })),
        // The start bit and the length are both in `c`; the instruction takes them as two operands.
        IntOp3::Bfi => format!(
            "([](unsigned int _a, unsigned int _b, unsigned int _c) -> unsigned int {{ unsigned int _d; asm(\"bfi.b32 %0, %1, %2, %3, %4;\" : \"=r\"(_d) : \"r\"(_a), \"r\"(_b), \"r\"(_c & 0xffu), \"r\"((_c >> 8) & 0xffu)); return _d; }}((unsigned int)({a}), (unsigned int)({b}), (unsigned int)({c})))"
        ),
        IntOp3::MadHi { signed } => three(format!("mad.hi.{}", if signed { "s32" } else { "u32" })),
        IntOp3::Dpx(op, ty) => dpx(op, ty, a, b, c),
    }
}

/// `inst %0, %1, %2<tail>;` in a lambda over the three operands.
fn asm(inst: &str, tail: &str, third: &str, a: &str, b: &str, c: &str) -> String {
    format!(
        "([](unsigned int _a, unsigned int _b, unsigned int _c) -> unsigned int {{ unsigned int _d; asm(\"{inst} %0, %1, %2{tail};\" : \"=r\"(_d) : \"r\"(_a), \"r\"(_b){third}); return _d; }}((unsigned int)({a}), (unsigned int)({b}), (unsigned int)({c})))"
    )
}

/// The DPX intrinsic (`__vimax3_s32` and its family).
fn dpx(op: DpxOp, ty: DpxType, a: &str, b: &str, c: &str) -> String {
    let head = match op {
        DpxOp::Max3 => "__vimax3",
        DpxOp::Min3 => "__vimin3",
        DpxOp::AddMax => "__viaddmax",
        DpxOp::AddMin => "__viaddmin",
    };
    let (suffix, ctype) = match ty {
        DpxType::U32 => ("_u32", "unsigned int"),
        DpxType::S32 => ("_s32", "int"),
        DpxType::S32Relu => ("_s32_relu", "int"),
        DpxType::U16x2 => ("_u16x2", "unsigned int"),
        DpxType::S16x2 => ("_s16x2", "unsigned int"),
        DpxType::S16x2Relu => ("_s16x2_relu", "unsigned int"),
    };
    format!("((unsigned int){head}{suffix}(({ctype})({a}), ({ctype})({b}), ({ctype})({c})))")
}
