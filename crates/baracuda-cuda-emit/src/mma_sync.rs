// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::Mma` over PTX `mma.sync.aligned` atoms and the 2:4 sparse `mma.sp` atoms.
//!
//! An atom is lowered when it equals one of the atoms listed in [`form`]; every other atom is declined by the caller.
//! In those atoms fragment value `v` of a lane is element `v` of the PTX operand list: two 16-bit elements share one
//! `.b32` register (even `v` in the low half), and `F32` / tf32 elements take one register each.
//!
//! # The sparse atoms (`m16n8k16`, `F16` or `Bf16`)
//!
//! They are the dense `m16n8k16` constructor with [`MmaAtom::with_sparse_24`] applied with these layouts (PTX ISA 9.5
//! section 9.7.16.6.2.1, Figures 121 and 122), with `tig = lane % 4` and `gid = lane / 4`:
//!
//! - compressed `A`: value `v` of a lane is row `gid + 8 * (v / 2)`, kept value `v % 2` of `k` group `tig` (compressed
//!   column `2 * tig + v % 2`), the flat modes `(4, 32) (8, 1) (2, 16) (2, 8)`;
//! - metadata (`U32` or `I32`): value `j` of a lane is row `gid + 8 * (j / 4)`, `k` group `j % 4`, the flat modes
//!   `(4, 0) (8, 1) (4, 16) (2, 8)`. The four lanes of a `gid` hold the same eight values.
//!
//! Each value's low four bits become one field of the 32-bit metadata operand, which the lanes with `tig = 0`
//! supply. As in PTX, the result is undefined unless the two positions of a field are increasing.

use unpopped::mma::MmaAtom;
use unpopped_vocab::ElementKind;
use unpopped_vocab::layout_algebra::Layout;

/// How an operand element reaches its `.b32` register.
#[derive(Clone, Copy)]
enum Input {
    F16,
    Bf16,
    /// Each `float` is rounded with `cvt.rna.tf32.f32`.
    Tf32,
}

fn flat(modes: &[(i64, i64)]) -> Option<Layout> {
    let leaves: Result<Vec<Layout>, _> = modes.iter().map(|&(s, d)| Layout::leaf(s, d)).collect();
    Layout::from_modes(&leaves.ok()?).ok()
}

/// The sparse atom over the dense `m16n8k16` atom `base` (see the module docs).
fn sparse_m16n8k16(base: MmaAtom, meta: ElementKind) -> Option<MmaAtom> {
    let a = flat(&[(4, 32), (8, 1), (2, 16), (2, 8)])?;
    let m = flat(&[(4, 0), (8, 1), (4, 16), (2, 8)])?;
    base.with_sparse_24(&a, (meta, &m)).ok()
}

/// Whether `atom` is the sparse atom over `base` with either metadata type.
fn is_sparse_of(atom: &MmaAtom, base: fn() -> MmaAtom) -> bool {
    atom.is_sparse()
        && [ElementKind::U32, ElementKind::I32]
            .into_iter()
            .any(|meta| sparse_m16n8k16(base(), meta).as_ref() == Some(atom))
}

/// The PTX shape and input type of an atom this module lowers.
fn form(atom: &MmaAtom) -> Option<(&'static str, Input)> {
    let is = |other: MmaAtom| *atom == other;
    if is_sparse_of(atom, MmaAtom::nvidia_m16n8k16_f16_f32) {
        return Some(("m16n8k16", Input::F16));
    }
    if is_sparse_of(atom, MmaAtom::nvidia_m16n8k16_bf16_f32) {
        return Some(("m16n8k16", Input::Bf16));
    }
    Some(if is(MmaAtom::nvidia_m16n8k16_f16_f32()) {
        ("m16n8k16", Input::F16)
    } else if is(MmaAtom::nvidia_m16n8k16_bf16_f32()) {
        ("m16n8k16", Input::Bf16)
    } else if is(MmaAtom::nvidia_m16n8k8_f16_f32()) {
        ("m16n8k8", Input::F16)
    } else if is(MmaAtom::nvidia_m16n8k8_bf16_f32()) {
        ("m16n8k8", Input::Bf16)
    } else if is(MmaAtom::nvidia_m16n8k8_tf32_f32()) {
        ("m16n8k8", Input::Tf32)
    } else if is(MmaAtom::nvidia_m16n8k4_tf32_f32()) {
        ("m16n8k4", Input::Tf32)
    } else {
        return None;
    })
}

/// The statements of the block that runs `atom` over the `Private` arrays `pv<a>`, `pv<b>`, `pv<c>` into `pv<d>`
/// (`d` may be `c`), with `extra` the atom's extra operands, or `None` when the atom is not one of [`form`]'s.
pub(crate) fn lines(atom: &MmaAtom, [a, b, c, d]: [u32; 4], extra: &[u32]) -> Option<Vec<String>> {
    let (shape, input) = form(atom)?;
    let meta = match (atom.is_sparse(), extra) {
        (false, []) => None,
        (true, [m]) => Some(*m),
        _ => return None,
    };
    let (kind, per_reg) = match input {
        Input::F16 => ("f16", 2),
        Input::Bf16 => ("bf16", 2),
        Input::Tf32 => ("tf32", 1),
    };
    let mut out = Vec::new();
    let mut ins = Vec::new();
    // The register count of each of A and B.
    let mut regs = [0u32; 2];
    for (which, (name, alloc)) in [("ra", a), ("rb", b)].into_iter().enumerate() {
        let n = atom.values(which) / per_reg;
        regs[which] = n;
        for r in 0..n {
            match input {
                Input::F16 | Input::Bf16 => {
                    let bits = if matches!(input, Input::F16) {
                        "__half_as_ushort"
                    } else {
                        "__bfloat16_as_ushort"
                    };
                    let (lo, hi) = (2 * r, 2 * r + 1);
                    out.push(format!(
                        "unsigned int {name}{r} = (unsigned int){bits}(pv{alloc}[{lo}]) | ((unsigned int){bits}(pv{alloc}[{hi}]) << 16);"
                    ));
                }
                Input::Tf32 => {
                    out.push(format!("unsigned int {name}{r};"));
                    out.push(format!(
                        "asm volatile(\"cvt.rna.tf32.f32 %0, %1;\" : \"=r\"({name}{r}) : \"f\"(pv{alloc}[{r}]));"
                    ));
                }
            }
            ins.push(format!("\"r\"({name}{r})"));
        }
    }
    let acc = atom.values(2);
    for r in 0..acc {
        out.push(format!("float rd{r};"));
        ins.push(format!("\"f\"(pv{c}[{r}])"));
    }
    if let Some(m) = meta {
        let fields: Vec<String> = (0..atom.values(3))
            .map(|j| format!("(((unsigned int)pv{m}[{j}] & 0xfu) << {})", 4 * j))
            .collect();
        out.push(format!("unsigned int rm = {};", fields.join(" | ")));
        ins.push("\"r\"(rm)".to_string());
    }
    // PTX operands in order D, A, B, C; each is a braced list, also when it holds one register (`ptxas` requires it).
    let mut next = 0;
    let operands: Vec<String> = [acc, regs[0], regs[1], acc]
        .into_iter()
        .map(|n| {
            let list: Vec<String> = (next..next + n).map(|i| format!("%{i}")).collect();
            next += n;
            format!("{{{}}}", list.join(", "))
        })
        .collect();
    let outs: Vec<String> = (0..acc).map(|r| format!("\"=f\"(rd{r})")).collect();
    let mut operands = operands.join(", ");
    let op = if meta.is_some() {
        // The metadata register, and the lane of each four that supplies it.
        operands.push_str(&format!(", %{next}, 0"));
        "mma.sp::ordered_metadata"
    } else {
        "mma"
    };
    out.push(format!(
        "asm volatile(\"{op}.sync.aligned.{shape}.row.col.f32.{kind}.{kind}.f32 {operands};\" : {} : {});",
        outs.join(", "),
        ins.join(", ")
    ));
    for r in 0..acc {
        out.push(format!("pv{d}[{r}] = rd{r};"));
    }
    Some(out)
}
