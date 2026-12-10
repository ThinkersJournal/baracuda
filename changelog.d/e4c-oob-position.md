kind: **BREAKING**: `Error::IndexOutOfRange` gains a `first` field
---
ROADMAP E4c: `Error::IndexOutOfRange` can name the first out-of-range index position in row-major order, as
KISS-OPS-6.11-0004 `reject` requires. New `IndexBoundsPlan::run_locating` (a two-word device buffer) and
`IndexBoundsPlan::check_located` fill `first: Some(position)`; `check` and the `run_checked` counters report
`first: None`. **Breaking:** a pattern that names every field of the variant must add `first` or `..`. New symbols
`baracuda_kernels_index_bounds_first_{i32,i64}_run`; the existing ones are unchanged.

Dependencies: `serde` is now required at 1.0.230 or later and `serde_json` at 1.0.157 or later.
