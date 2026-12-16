// SPDX-License-Identifier: MIT OR Apache-2.0
//! INT8 calibration: the Rust side of `nvinfer1::IInt8Calibrator`.
//!
//! TensorRT calls a calibrator while it builds an INT8 engine from a weakly typed network: it asks for batches of
//! input data until the calibrator says there are no more, then writes the scale table it derived. A table written by
//! an earlier build can be handed back through [`Int8Calibrator::read_cache`], which skips the batches entirely.
//! Implicit INT8 quantization is deprecated since TensorRT 10.1; this is the way to calibrate it.

use std::ffi::{CStr, c_char, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};

use baracuda_tensorrt::{Error, Result};
use baracuda_tensorrt_sys::builder as ffi;

/// The calibration algorithm (`nvinfer1::CalibrationAlgoType`, the two TensorRT 10 still builds).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum CalibrationAlgorithm {
    /// `IInt8EntropyCalibrator2`: minimises information loss; the usual choice for convolutional networks.
    Entropy,
    /// `IInt8MinMaxCalibrator`: scales to the observed range; the usual choice for transformer networks.
    MinMax,
}

/// A device address of one input batch (a `CUdeviceptr`), for [`Int8Calibrator::next_batch`].
pub type DeviceAddress = u64;

/// Feeds a build with calibration data and keeps its scale table.
///
/// Called from inside the build, on the building thread. A panic in any method is caught and ends calibration, which
/// makes the build fail rather than unwind through TensorRT.
pub trait Int8Calibrator {
    /// The batch size every [`next_batch`](Self::next_batch) provides, which has to match the network input's batch.
    fn batch_size(&self) -> i32;

    /// The device addresses of the next batch, one per name in `names` (the network inputs, in order), or `None` once
    /// calibration data is used up. Each address has to hold [`batch_size`](Self::batch_size) samples of that input and
    /// stay valid until the next call.
    fn next_batch(&mut self, names: &[&str]) -> Option<Vec<DeviceAddress>>;

    /// A cache from an earlier build to reuse (no batches are requested then), or `None` to calibrate. The bytes are
    /// opaque: hand back exactly what [`write_cache`](Self::write_cache) received; never parse, edit or construct one.
    fn read_cache(&mut self) -> Option<Vec<u8>> {
        None
    }

    /// Receives the cache TensorRT derived, for [`read_cache`](Self::read_cache) on a later build. Opaque: store it
    /// verbatim and do not interpret it.
    fn write_cache(&mut self, _table: &[u8]) {}
}

/// What the C++ calibrator calls back into. Boxed so its address is stable; passed as the callbacks' `user`.
struct State {
    calibrator: Box<dyn Int8Calibrator>,
    /// Backs the pointer `read_cache` returns, which TensorRT reads after the call.
    cache: Vec<u8>,
    /// Backs the `names` and device addresses of the current batch.
    addresses: Vec<DeviceAddress>,
}

/// A calibrator installed on a config: the C++ object plus the state it calls. Dropped after the config.
#[derive(Debug)]
pub(crate) struct Installed {
    raw: *mut c_void,
    _state: Box<State>,
}

impl std::fmt::Debug for State {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("State").finish_non_exhaustive()
    }
}

impl Installed {
    pub(crate) fn new(
        calibrator: Box<dyn Int8Calibrator>,
        algorithm: CalibrationAlgorithm,
    ) -> Result<Self> {
        let mut state = Box::new(State {
            calibrator,
            cache: Vec::new(),
            addresses: Vec::new(),
        });
        let callbacks = ffi::trtCalibratorCallbacks {
            batch_size,
            get_batch,
            read_cache,
            write_cache,
        };
        let algo = match algorithm {
            CalibrationAlgorithm::Entropy => 0,
            CalibrationAlgorithm::MinMax => 1,
        };
        let user = (&mut *state as *mut State).cast::<c_void>();
        // SAFETY: `callbacks` are `extern "C"` functions below that cast `user` back to the `State` it points to; the box keeps that address until `Drop`, which destroys the C++ object first.
        let raw = unsafe { ffi::trtCalibratorCreate(algo, callbacks, user) };
        if raw.is_null() {
            return Err(Error::NullHandle {
                op: "createCalibrator",
            });
        }
        Ok(Self { raw, _state: state })
    }

    pub(crate) fn raw(&self) -> *mut c_void {
        self.raw
    }
}

impl Drop for Installed {
    fn drop(&mut self) {
        // SAFETY: `raw` came from `trtCalibratorCreate` and is destroyed once; the config that held it was destroyed first.
        unsafe { ffi::trtCalibratorDestroy(self.raw) };
    }
}

/// # Safety
/// `user` is the `State` pointer `Installed::new` gave the C++ calibrator, alive while TensorRT can call it.
unsafe fn state<'a>(user: *mut c_void) -> &'a mut State {
    unsafe { &mut *user.cast::<State>() }
}

unsafe extern "C" fn batch_size(user: *mut c_void) -> i32 {
    // SAFETY: see `state`.
    let st = unsafe { state(user) };
    catch_unwind(AssertUnwindSafe(|| st.calibrator.batch_size())).unwrap_or(0)
}

unsafe extern "C" fn get_batch(
    user: *mut c_void,
    bindings: *mut *mut c_void,
    names: *mut *const c_char,
    n: i32,
) -> bool {
    // SAFETY: see `state`.
    let st = unsafe { state(user) };
    let n = usize::try_from(n).unwrap_or(0);
    // SAFETY: TensorRT passes `n` names, each a NUL-terminated string valid for this call.
    let names: Vec<&str> = (0..n)
        .map(|i| {
            unsafe { CStr::from_ptr(*names.add(i)) }
                .to_str()
                .unwrap_or("")
        })
        .collect();
    let next = catch_unwind(AssertUnwindSafe(|| st.calibrator.next_batch(&names)))
        .ok()
        .flatten();
    match next {
        Some(addrs) if addrs.len() == n => {
            st.addresses = addrs;
            for (i, a) in st.addresses.iter().enumerate() {
                // SAFETY: `bindings` has room for `n` pointers.
                unsafe { *bindings.add(i) = *a as usize as *mut c_void };
            }
            true
        }
        _ => false,
    }
}

unsafe extern "C" fn read_cache(user: *mut c_void, length: *mut usize) -> *const c_void {
    // SAFETY: see `state`.
    let st = unsafe { state(user) };
    let table = catch_unwind(AssertUnwindSafe(|| st.calibrator.read_cache()))
        .ok()
        .flatten();
    match table {
        Some(t) if !t.is_empty() => {
            st.cache = t;
            // SAFETY: `length` is TensorRT's out-parameter.
            unsafe { *length = st.cache.len() };
            st.cache.as_ptr().cast()
        }
        _ => {
            // SAFETY: as above.
            unsafe { *length = 0 };
            std::ptr::null()
        }
    }
}

unsafe extern "C" fn write_cache(user: *mut c_void, data: *const c_void, length: usize) {
    // SAFETY: see `state`.
    let st = unsafe { state(user) };
    // SAFETY: TensorRT passes `length` readable bytes at `data`.
    let table = unsafe { std::slice::from_raw_parts(data.cast::<u8>(), length) };
    let _ = catch_unwind(AssertUnwindSafe(|| st.calibrator.write_cache(table)));
}
