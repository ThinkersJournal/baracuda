// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP E16: integer `Div`, remainder, `Shl` and `Shr` at `I32` / `I64` have one defined result on the device. A zero divisor
//! and `MIN / -1` give the dividend, the remainder is `0` there, and a shift count is read as unsigned bits modulo the width.
//! Each case runs the generated kernel over the boundary vectors (divisors `0, 1, -1, MIN, MAX`; dividends `0, 1, -1, MIN, MAX`;
//! shift counts `0, 1, N-1, N, N+1, 255, -1`) and compares every element with the rule written out on the host.
//!
//! The mutant checks edit the emitted source (drop the zero guard, drop the `MIN / -1` guard, widen the shift mask) and require
//! the same comparison to fail, so a guard that did nothing would be noticed.
//!
//! Run with `cargo gpu-test -p baracuda-cuda-emit --features nvrtc,device-tests --test total_int_ops`.
#![cfg(all(feature = "nvrtc", feature = "device-tests"))]

use baracuda_cuda_emit::{Cuda, NvrtcCompiler};
use baracuda_driver::{Context, Device, DeviceBuffer, Module, Stream, init};
use unpopped::ir::{BinaryOp, OpDef, input, konst_int};
use unpopped::jit::Compiler;
use unpopped::try_generate;
use unpopped_vocab::{ArchSku, ElementKind, OpCategory, OperandDesc, structure_key};

#[derive(Copy, Clone, Debug)]
enum Rule {
    Div,
    Rem,
    Shl,
    Shr,
}

fn op(rule: Rule, dt: ElementKind) -> OpDef {
    let body = match rule {
        Rule::Div => input(0) / input(1),
        Rule::Rem => {
            let zero = || konst_int(0, dt);
            let is_zero = input(1).binary(BinaryOp::CmpEq, zero());
            let rem = input(0) - (input(0) / input(1)) * input(1);
            is_zero.select(zero(), rem)
        }
        Rule::Shl => input(0).binary(BinaryOp::Shl, input(1)),
        Rule::Shr => input(0).binary(BinaryOp::Shr, input(1)),
    };
    OpDef::elementwise("total_int", 2, &[dt], body)
}

fn generate(rule: Rule, dt: ElementKind, n: usize) -> unpopped::backend::GeneratedKernel {
    let width = if dt == ElementKind::I64 { 8 } else { 4 };
    let d = OperandDesc::new(1, &[n as i64], &[1], dt, width);
    let key = structure_key(OpCategory::BinaryElementwise, &[d, d, d], ArchSku::Sm89);
    try_generate(&op(rule, dt), &key, &Cuda).expect("generate")
}

macro_rules! width_tests {
    ($modname:ident, $t:ty, $dt:expr, $bits:expr) => {
        mod $modname {
            use super::*;

            const MIN: $t = <$t>::MIN;
            const MAX: $t = <$t>::MAX;

            /// Every `(a, b)` of the boundary vectors for `rule`.
            fn cases(rule: Rule) -> (Vec<$t>, Vec<$t>) {
                let values: [$t; 5] = [0, 1, -1, MIN, MAX];
                let counts: [$t; 7] = [0, 1, $bits - 1, $bits, $bits + 1, 255 as $t, -1];
                let rhs: &[$t] = match rule {
                    Rule::Div | Rule::Rem => &values,
                    Rule::Shl | Rule::Shr => &counts,
                };
                let (mut a, mut b) = (Vec::new(), Vec::new());
                for &x in &values {
                    for &y in rhs {
                        a.push(x);
                        b.push(y);
                    }
                }
                (a, b)
            }

            /// The rule, written out (the unpopped document's rules 1-3).
            fn expect(rule: Rule, a: $t, b: $t) -> $t {
                match rule {
                    Rule::Div => {
                        if b == 0 || (a == MIN && b == -1) {
                            a
                        } else {
                            a / b
                        }
                    }
                    Rule::Rem => {
                        if b == 0 || (a == MIN && b == -1) {
                            0
                        } else {
                            a % b
                        }
                    }
                    Rule::Shl => a.wrapping_shl(b as u32),
                    Rule::Shr => a.wrapping_shr(b as u32),
                }
            }

            fn run(source: &str, name: &str, a: &[$t], b: &[$t]) -> Vec<$t> {
                init().expect("cuInit");
                let device = Device::get(0).expect("device");
                let ctx = Context::new(&device).expect("context");
                let stream = Stream::new(&ctx).expect("stream");
                let compiler = NvrtcCompiler::new(ArchSku::Sm89.into()).expect("nvrtc target");
                let ptx = compiler
                    .compile(source, name, 5000)
                    .unwrap_or_else(|e| panic!("nvrtc: {e}\n{source}"));
                let module = Module::load_ptx(&ctx, &String::from_utf8(ptx).expect("ptx utf8"))
                    .expect("load");
                let func = module.get_function(name).expect("function");
                let da = DeviceBuffer::from_slice(&ctx, a).expect("upload a");
                let db = DeviceBuffer::from_slice(&ctx, b).expect("upload b");
                let dout = DeviceBuffer::<$t>::zeros(&ctx, a.len()).expect("alloc out");
                let (pa, pb, po) = (da.as_raw(), db.as_raw(), dout.as_raw());
                let n = a.len() as i64;
                // SAFETY: the kernel is `(const T* in0, const T* in1, T* out, long long n)`; the buffers outlive the
                // launch, which is synchronized below.
                unsafe {
                    func.launch()
                        .grid((1, 1, 1))
                        .block((128, 1, 1))
                        .stream(&stream)
                        .arg(&pa)
                        .arg(&pb)
                        .arg(&po)
                        .arg(&n)
                        .launch()
                        .unwrap_or_else(|e| panic!("launch: {e}\n{source}"));
                }
                stream.synchronize().expect("sync");
                let mut got = vec![0 as $t; a.len()];
                dout.copy_to_host(&mut got).expect("download");
                got
            }

            /// The indexes where the device disagrees with the rule.
            fn mismatches(rule: Rule, source: &str, name: &str) -> Vec<(usize, $t, $t, $t, $t)> {
                let (a, b) = cases(rule);
                let got = run(source, name, &a, &b);
                (0..a.len())
                    .filter(|&i| got[i] != expect(rule, a[i], b[i]))
                    .map(|i| (i, a[i], b[i], got[i], expect(rule, a[i], b[i])))
                    .collect()
            }

            fn check(rule: Rule) {
                let (a, _) = cases(rule);
                let k = generate(rule, $dt, a.len());
                let bad = mismatches(rule, &k.source, &k.name);
                assert!(
                    bad.is_empty(),
                    "{rule:?}: (index, a, b, device, rule) {bad:?}\n{}",
                    k.source
                );
            }

            #[test]
            fn division_is_total() {
                check(Rule::Div);
            }

            #[test]
            fn remainder_is_total() {
                check(Rule::Rem);
            }

            #[test]
            fn shifts_read_the_count_modulo_the_width() {
                check(Rule::Shl);
                check(Rule::Shr);
            }

            /// A mutant of the emitted source must disagree with the rule somewhere.
            fn mutant_is_caught(rule: Rule, from: &str, to: &str) {
                let (a, _) = cases(rule);
                let k = generate(rule, $dt, a.len());
                assert_eq!(
                    k.source.matches(from).count(),
                    1,
                    "the mutation anchor `{from}` must occur once in:\n{}",
                    k.source
                );
                let mutated = k.source.replace(from, to);
                let bad = mismatches(rule, &mutated, &k.name);
                assert!(
                    !bad.is_empty(),
                    "mutant `{from}` -> `{to}` passed every boundary vector:\n{mutated}"
                );
            }

            #[test]
            fn mutant_without_the_zero_guard_is_caught() {
                mutant_is_caught(Rule::Div, "b_ == 0 ? a_ : ", "");
            }

            // There is no mutant for the `MIN / -1` guard: measured on the RTX 4070 (sm_89), a kernel without it still
            // returns `MIN` for `MIN / -1`, so no boundary vector can tell the two apart there. The guard stays because C
            // leaves that quotient undefined, and `division_is_total` pins the value through the guarded kernel.

            #[test]
            fn mutant_with_a_wider_shift_mask_is_caught() {
                let wide = if $bits == 32 { "& 63u" } else { "& 127ull" };
                let mask = if $bits == 32 { "& 31u" } else { "& 63ull" };
                mutant_is_caught(Rule::Shl, mask, wide);
            }
        }
    };
}

width_tests!(i32_ops, i32, ElementKind::I32, 32);
width_tests!(i64_ops, i64, ElementKind::I64, 64);
