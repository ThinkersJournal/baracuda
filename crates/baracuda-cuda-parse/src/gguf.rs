// SPDX-License-Identifier: MIT OR Apache-2.0
//! The GGUF block layouts of Baracuda's `baracuda_gguf.cuh`, for
//! [`LiftContext::with_struct_layout`].
//!
//! The walker derives no layout, so a kernel that reads a `block_*` struct
//! through a byte pointer is declined unless the caller states one. The numbers
//! are `sizeof` and `offsetof` as printed by the compiled harness
//! `docs/gguf-layouts/layout_harness.cu` (`nvcc` 13.3, x86-64 Windows); a test
//! compares this table with that harness's recorded output.

use unpopped_convert::{FieldLayout, LiftContext, StructLayout};

/// `(field, offsetof, element type, element count)`.
type Field = (&'static str, u32, &'static str, u32);

/// `(struct, sizeof, fields)`.
const GGUF_BLOCKS: &[(&str, u32, &[Field])] = &[
    (
        "block_q4_0",
        18,
        &[("d", 0, "half", 1), ("qs", 2, "uint8_t", 16)],
    ),
    (
        "block_q4_1",
        20,
        &[("dm", 0, "half2", 1), ("qs", 4, "uint8_t", 16)],
    ),
    (
        "block_q5_0",
        22,
        &[
            ("d", 0, "half", 1),
            ("qh", 2, "uint8_t", 4),
            ("qs", 6, "uint8_t", 16),
        ],
    ),
    (
        "block_q5_1",
        24,
        &[
            ("dm", 0, "half2", 1),
            ("qh", 4, "uint8_t", 4),
            ("qs", 8, "uint8_t", 16),
        ],
    ),
    (
        "block_q8_0",
        34,
        &[("d", 0, "half", 1), ("qs", 2, "int8_t", 32)],
    ),
    (
        "block_q2_K",
        84,
        &[
            ("scales", 0, "uint8_t", 16),
            ("qs", 16, "uint8_t", 64),
            ("dm", 80, "half2", 1),
        ],
    ),
    (
        "block_q3_K",
        110,
        &[
            ("hmask", 0, "uint8_t", 32),
            ("qs", 32, "uint8_t", 64),
            ("scales", 96, "uint8_t", 12),
            ("d", 108, "half", 1),
        ],
    ),
    (
        "block_q4_K",
        144,
        &[
            ("dm", 0, "half2", 1),
            ("scales", 4, "uint8_t", 12),
            ("qs", 16, "uint8_t", 128),
        ],
    ),
    (
        "block_q5_K",
        176,
        &[
            ("dm", 0, "half2", 1),
            ("scales", 4, "uint8_t", 12),
            ("qh", 16, "uint8_t", 32),
            ("qs", 48, "uint8_t", 128),
        ],
    ),
    (
        "block_q6_K",
        210,
        &[
            ("ql", 0, "uint8_t", 128),
            ("qh", 128, "uint8_t", 64),
            ("scales", 192, "int8_t", 16),
            ("d", 208, "half", 1),
        ],
    ),
    (
        "block_q8_K",
        292,
        &[
            ("d", 0, "float", 1),
            ("qs", 4, "int8_t", 256),
            ("bsums", 260, "int16_t", 16),
        ],
    ),
];

/// The layout of every GGUF block struct, by its unqualified C name.
pub fn gguf_struct_layouts() -> impl Iterator<Item = (&'static str, StructLayout)> {
    GGUF_BLOCKS.iter().map(|&(name, size, fields)| {
        let fields = fields
            .iter()
            .map(|&(field, offset, elem, count)| FieldLayout::new(field, offset, elem, count))
            .collect();
        (name, StructLayout::new(size, fields))
    })
}

/// `ctx` with every GGUF block layout supplied.
///
/// A kernel that writes a buffer it reads through one of these layouts is
/// declined by the walker.
#[must_use]
pub fn with_gguf_layouts(ctx: LiftContext) -> LiftContext {
    gguf_struct_layouts().fold(ctx, |ctx, (name, layout)| {
        ctx.with_struct_layout(name, layout)
    })
}
