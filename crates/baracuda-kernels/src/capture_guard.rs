// SPDX-License-Identifier: MIT OR Apache-2.0
//! The plans that create a vendor handle, plan or generator lazily on their first `run` (cuDNN, cuFFT, cuRAND, cuSOLVER, cuBLAS) must not
//! create it while the stream is capturing: creation allocates device memory, which a capture does not allow. They return
//! [`Error::Unsupported`] and create nothing. A plan that already has its handle is unaffected.
//!
//! The dense GEMM plan keeps its own pool and check. Handle creation outside the plans and the `baracuda-kernels-sys` facades is not covered.

use baracuda_cutlass::{Error, Result};
use baracuda_driver::Stream;

/// Refuse a handle, plan or generator creation while `stream` is capturing. A failed query reads as "not capturing".
pub(crate) fn refuse_create_in_capture(stream: &Stream) -> Result<()> {
    if stream.is_capturing().unwrap_or(false) {
        return Err(Error::Unsupported(
            "baracuda-kernels: this plan has no vendor handle yet and the stream is capturing; run the plan once, or build its handle, before beginning the capture",
        ));
    }
    Ok(())
}
