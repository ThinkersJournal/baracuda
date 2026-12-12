// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::Mma` over dense PTX `mma.sync.aligned` atoms.
//!
//! An atom is lowered when it equals one of the shipped constructors listed in [`form`]; every other atom is declined
//! by the caller. In those atoms fragment value `v` of a lane is element `v` of the PTX operand list: two 16-bit
//! elements share one `.b32` register (even `v` in the low half), and `F32` / tf32 elements take one register each.

use unpopped::mma::MmaAtom;

/// How an operand element reaches its `.b32` register.
#[derive(Clone, Copy)]
enum Input {
    F16,
    Bf16,
    /// Each `float` is rounded with `cvt.rna.tf32.f32`.
    Tf32,
}

/// The PTX shape and input type of an atom this module lowers.
fn form(atom: &MmaAtom) -> Option<(&'static str, Input)> {
    let is = |other: MmaAtom| *atom == other;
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
/// (`d` may be `c`), or `None` when the atom is not one of [`form`]'s.
pub(crate) fn lines(atom: &MmaAtom, a: u32, b: u32, c: u32, d: u32) -> Option<Vec<String>> {
    let (shape, input) = form(atom)?;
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
    out.push(format!(
        "asm volatile(\"mma.sync.aligned.{shape}.row.col.f32.{kind}.{kind}.f32 {};\" : {} : {});",
        operands.join(", "),
        outs.join(", "),
        ins.join(", ")
    ));
    for r in 0..acc {
        out.push(format!("pv{d}[{r}] = rd{r};"));
    }
    Some(out)
}
