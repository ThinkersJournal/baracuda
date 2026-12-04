// SPDX-License-Identifier: MIT OR Apache-2.0
//! The GGUF layout table against the `nvcc` harness output, and the lift with it.

use std::collections::BTreeMap;

use baracuda_cuda_parse::{CUDA, gguf_struct_layouts, with_gguf_layouts};
use unpopped::exec::LaunchShape;
use unpopped_convert::{KernelLiftError, LiftContext, lift_kernel_in};

/// One line per struct and per field, in the harness's own words.
fn table_lines() -> BTreeMap<String, Vec<String>> {
    gguf_struct_layouts()
        .map(|(name, l)| {
            let mut lines = vec![format!("size={}", l.size)];
            lines.extend(l.fields.iter().map(|f| {
                format!(
                    "{} offset={} elem={} count={}",
                    f.name, f.offset, f.elem, f.count
                )
            }));
            (name.to_string(), lines)
        })
        .collect()
}

#[test]
fn the_table_is_the_harness_output() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../docs/gguf-layouts/layout_harness.out"
    );
    let out = std::fs::read_to_string(path).expect("the recorded harness output");
    let mut want: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for line in out.lines() {
        let w: Vec<&str> = line.split_whitespace().collect();
        match w.as_slice() {
            // `block_ctl` is the harness's control, not a GGUF block.
            [_, "block_ctl", ..] => {}
            ["STRUCT", name, size, _align] => {
                want.insert(name.to_string(), vec![size.replacen("sizeof=", "size=", 1)]);
            }
            ["FIELD", name, field, offset, elem, count, _bytes] => {
                want.get_mut(*name)
                    .expect("a FIELD after its STRUCT")
                    .push(format!("{field} {offset} {elem} {count}"));
            }
            _ => panic!("unrecognised line: {line}"),
        }
    }
    assert_eq!(want.len(), 11);
    assert_eq!(table_lines(), want);
}

const READ: &str = "__global__ void k(const void* vx, float* out) {
    const block_q8_K* x = (const block_q8_K*)vx;
    out[0] = x[0].d;
}";

fn lift(ctx: &LiftContext) -> Result<(), String> {
    match lift_kernel_in(&CUDA, READ, "k", ctx) {
        Ok(_) => Ok(()),
        Err(KernelLiftError::NotYetLifted { construct, .. }) => Err(construct),
        Err(other) => Err(format!("{other:?}")),
    }
}

#[test]
fn a_block_read_lifts_only_with_the_layouts() {
    let ctx = LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    assert!(lift(&ctx).is_err(), "control: no layout, no lift");
    assert_eq!(lift(&with_gguf_layouts(ctx)), Ok(()));
}
