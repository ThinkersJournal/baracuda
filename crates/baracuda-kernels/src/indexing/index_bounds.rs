// SPDX-License-Identifier: MIT OR Apache-2.0
//! `IndexBoundsPlan`: the device-side bounds check that lets a caller raise on an out-of-range
//! index, as torch does (ROADMAP E4).
//!
//! The indexing plans (`IndexSelectPlan`, `GatherPlan`, `ScatterPlan`, `ScatterAddPlan`,
//! `IndexAddPlan` and their backwards) skip an out-of-range or negative index and leave the output
//! cell untouched: a kernel cannot raise. This plan counts such values in an index buffer into a
//! device `u32` word without touching `src` or `out`:
//!
//! 1. `plan.run(...)` on the same stream, before or after the indexing launch (it reads only the
//!    index buffer). No host sync is added, so a captured graph replays it.
//! 2. `plan.check(...)` at the next synchronisation point: it synchronises the stream, reads the
//!    word and returns [`Error::IndexOutOfRange`] when it is non-zero.
//!
//! To also learn **where** (KISS-OPS-6.11-0004 `reject` names the first out-of-bounds position in
//! row-major order), use [`IndexBoundsPlan::run_locating`] with a **two**-word buffer, then
//! [`IndexBoundsPlan::check_located`]. The `run_checked` launches of the indexing plans only count;
//! run this pass over the same index buffer to get the position.
//!
//! The index buffer is read as a flat, contiguous array of `numel` values (the shape the indexing
//! plans take; a strided index view must be made contiguous first). `bound` is the extent of the
//! indexed axis (`src_dim_size`). With `clear = false` the count accumulates onto the word, so one
//! word can cover every index buffer of a step.

use baracuda_cutlass::{Error, Result};
use baracuda_driver::{DeviceBuffer, Stream};
use baracuda_kernels_types::{IndexElement, IndexElementKind, TensorRef};
use core::ffi::c_void;

use super::gather::map_status;

/// Args for [`IndexBoundsPlan::run`].
#[derive(Debug)]
pub struct IndexBoundsArgs<'a, I: IndexElement> {
    /// The index buffer to check (read as `numel()` contiguous values).
    pub index: TensorRef<'a, I, 1>,
    /// Zero the counter word before counting (`false` accumulates).
    pub clear: bool,
}

/// Counts index values outside `[0, bound)` on the device.
#[derive(Copy, Clone, Debug)]
pub struct IndexBoundsPlan {
    bound: i64,
}

impl IndexBoundsPlan {
    /// A check against the axis extent `bound` (`>= 0`).
    pub fn new(bound: i64) -> Result<Self> {
        if bound < 0 {
            return Err(Error::InvalidProblem(
                "baracuda-kernels::IndexBoundsPlan: bound must be non-negative",
            ));
        }
        Ok(Self { bound })
    }

    /// Enqueue the check; the count lands in `flag[0]`.
    pub fn run<I: IndexElement>(
        &self,
        stream: &Stream,
        flag: &mut DeviceBuffer<u32>,
        args: IndexBoundsArgs<'_, I>,
    ) -> Result<()> {
        self.launch(stream, flag, args, false)
    }

    /// As [`run`](Self::run), and also record the first out-of-range position. `flag` needs two
    /// words: the count, then an encoded position that only [`check_located`](Self::check_located)
    /// should read. With `clear = false` the smallest position over all the accumulated buffers is
    /// kept; it does not say which buffer it came from. Positions past `u32::MAX - 1` are reported
    /// as `u32::MAX - 1`.
    pub fn run_locating<I: IndexElement>(
        &self,
        stream: &Stream,
        flag: &mut DeviceBuffer<u32>,
        args: IndexBoundsArgs<'_, I>,
    ) -> Result<()> {
        self.launch(stream, flag, args, true)
    }

    fn launch<I: IndexElement>(
        &self,
        stream: &Stream,
        flag: &mut DeviceBuffer<u32>,
        args: IndexBoundsArgs<'_, I>,
        locate: bool,
    ) -> Result<()> {
        let words = if locate { 2 } else { 1 };
        if flag.len() < words {
            return Err(Error::BufferTooSmall {
                needed: words,
                got: flag.len(),
            });
        }
        let n = args.index.numel();
        if (args.index.data().len() as i64) < n {
            return Err(Error::BufferTooSmall {
                needed: n as usize,
                got: args.index.data().len(),
            });
        }
        let idx = args.index.data().as_raw().0 as *const c_void;
        let flag_ptr = flag.as_raw().0 as *mut c_void;
        let clear = i32::from(args.clear);
        use baracuda_kernels_sys as sys;
        let entry = match (I::KIND, locate) {
            (IndexElementKind::I32, false) => sys::baracuda_kernels_index_bounds_i32_run,
            (IndexElementKind::I64, false) => sys::baracuda_kernels_index_bounds_i64_run,
            (IndexElementKind::I32, true) => sys::baracuda_kernels_index_bounds_first_i32_run,
            (IndexElementKind::I64, true) => sys::baracuda_kernels_index_bounds_first_i64_run,
            _ => {
                return Err(Error::Unsupported(
                    "baracuda-kernels::IndexBoundsPlan: index dtype must be i32 or i64",
                ));
            }
        };
        // SAFETY: `idx` holds at least `n` values of `I` and `flag` at least `words` words, both
        // checked above.
        let status = unsafe { entry(n, self.bound, idx, flag_ptr, clear, stream.as_raw()) };
        map_status(status)
    }

    /// Synchronise `stream`, read the counter word and raise if any index was out of range.
    pub fn check(stream: &Stream, flag: &DeviceBuffer<u32>) -> Result<()> {
        stream.synchronize()?;
        let mut host = vec![0u32; flag.len()];
        flag.copy_to_host(&mut host)?;
        match host.first().copied().unwrap_or(0) {
            0 => Ok(()),
            count => Err(Error::IndexOutOfRange { count, first: None }),
        }
    }

    /// [`check`](Self::check) for a buffer filled by [`run_locating`](Self::run_locating): the
    /// error also names the first out-of-range position.
    pub fn check_located(stream: &Stream, flag: &DeviceBuffer<u32>) -> Result<()> {
        if flag.len() < 2 {
            return Err(Error::BufferTooSmall {
                needed: 2,
                got: flag.len(),
            });
        }
        stream.synchronize()?;
        let mut host = vec![0u32; flag.len()];
        flag.copy_to_host(&mut host)?;
        match host[0] {
            0 => Ok(()),
            count => Err(Error::IndexOutOfRange {
                count,
                // 0 means no position was recorded (the count came from a counting-only launch).
                first: (host[1] != 0).then(|| u64::from(!host[1])),
            }),
        }
    }
}
