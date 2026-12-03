// SPDX-License-Identifier: MIT OR Apache-2.0
//! One helper for the facades that create a vendor handle or plan per call (cuBLAS `gemm_dense` pool misses, cuDNN, cuSOLVER, cuRAND,
//! cuFFT): creating a handle allocates device memory, which a stream capture does not allow. A facade that would create one while its
//! stream is capturing returns [`NOT_SUPPORTED`] (status `3`, the crate-level "not supported") and creates nothing; the caller creates the
//! handle or plan before beginning the capture.
//!
//! Each facade has its own device test (`capture_refusal_facades.rs`).

use core::ffi::c_void;

/// Status `3`: not supported (here: a handle or plan would have to be created inside a stream capture).
pub(crate) const NOT_SUPPORTED: i32 = 3;

unsafe extern "C" {
    /// `cuStreamIsCapturing` (CUDA driver API): the stream's capture status (`0` none, `1` active, `2` invalidated).
    fn cuStreamIsCapturing(stream: *mut c_void, status: *mut i32) -> i32;
}

/// Whether `stream` is capturing (active or invalidated). A failed query reads as "not capturing".
pub(crate) fn stream_is_capturing(stream: *mut c_void) -> bool {
    let mut status: i32 = 0;
    let st = unsafe { cuStreamIsCapturing(stream, &mut status as *mut _) };
    st == 0 && status != 0
}

/// The status for a failed handle or plan creation: [`NOT_SUPPORTED`] if `stream` began capturing after the facade's first query (another
/// thread can start a capture between the query and the creation), else `5` (internal).
pub(crate) fn create_failed_status(stream: *mut c_void) -> i32 {
    if stream_is_capturing(stream) {
        NOT_SUPPORTED
    } else {
        5
    }
}
