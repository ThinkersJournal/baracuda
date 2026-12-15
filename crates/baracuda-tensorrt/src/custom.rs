// SPDX-License-Identifier: MIT OR Apache-2.0
//! TensorRT plugins written in Rust: implement [`CustomPlugin`], register it
//! with [`register_plugin`], and add it to a network with
//! `baracuda_tensorrt_builder::Network::add_plugin`.
//!
//! All inputs and outputs are in linear layout, `Float` unless the plugin says
//! otherwise ([`CustomPlugin::output_type`], [`CustomPlugin::supports_types`]). Register before
//! deserializing an engine that uses the plugin: TensorRT recreates it from the
//! bytes [`CustomPlugin::state`] returned when the engine was built.

use std::ffi::CString;
use std::os::raw::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use baracuda_tensorrt_sys::{self as sys, registry as ffi};

use crate::{DataType, Dims, Error, PluginRegistry, Result};

/// The size of one output dimension.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum DimSource {
    /// The size of dimension `axis` of input `input`.
    Input {
        /// Which input.
        input: usize,
        /// Which of its axes.
        axis: usize,
    },
    /// The value at `index` of shape input `input` (an `Int32` shape tensor given to
    /// `add_plugin_with_shape_inputs`), so the output's size follows a runtime shape value.
    ShapeInput {
        /// Which shape input.
        input: usize,
        /// Which of its values.
        index: usize,
    },
    /// A fixed size.
    Const(i64),
}

/// One input or output of a running plugin.
#[derive(Copy, Clone, Debug)]
pub struct PluginTensor {
    /// Device pointer to the `f32` elements.
    pub data: *mut c_void,
    /// The shape for this run.
    pub dims: Dims,
    /// The element type.
    pub dtype: DataType,
}

/// A TensorRT layer implemented in Rust.
///
/// One value is shared by every copy TensorRT makes of the layer, so it is
/// called from several execution contexts at once.
pub trait CustomPlugin: Send + Sync + 'static {
    /// Number of outputs, at least one. Asked once, when the plugin is created.
    fn output_count(&self) -> usize;

    /// The shape of output `output`, given the rank of each input. `None`
    /// rejects inputs the plugin cannot take.
    fn output_shape(&self, output: usize, input_ranks: &[usize]) -> Option<Vec<DimSource>>;

    /// [`CustomPlugin::output_shape`] for a plugin given shape inputs: `shape_lens` holds the
    /// number of values in each. The default ignores them. Override it to use
    /// [`DimSource::ShapeInput`].
    fn output_shape_with_shapes(
        &self,
        output: usize,
        input_ranks: &[usize],
        _shape_lens: &[usize],
    ) -> Option<Vec<DimSource>> {
        self.output_shape(output, input_ranks)
    }

    /// Bytes stored in a serialized engine and handed back to the factory.
    fn state(&self) -> Vec<u8> {
        Vec::new()
    }

    /// Launch the work on `stream` (a `CUstream`, with its context current).
    /// Read only the inputs and write only the outputs, each `dims` elements
    /// long, and order all of it on `stream`. Returning `false` fails the run.
    fn enqueue(
        &self,
        inputs: &[PluginTensor],
        outputs: &[PluginTensor],
        stream: *mut c_void,
    ) -> bool;

    /// The element type of output `output`, given the type of each input, or `None`
    /// to reject the inputs. The default takes only `Float` inputs and gives `Float`.
    fn output_type(&self, _output: usize, input_types: &[DataType]) -> Option<DataType> {
        input_types
            .iter()
            .all(|&t| t == DataType::Float)
            .then_some(DataType::Float)
    }

    /// Whether these element types can go together: `types` holds the types of the
    /// first inputs, then outputs, up to the position TensorRT is asking about (so
    /// the last entry is the one being decided). The default accepts `Float` only.
    fn supports_types(&self, types: &[DataType]) -> bool {
        types.iter().all(|&t| t == DataType::Float)
    }

    /// The input whose memory output `output` shares (read-modify-write), or `None`.
    /// TensorRT asks only when the builder config turned on aliased plugin I/O
    /// (`BuilderConfig::set_aliased_plugin_io`); it may copy the input first, so the
    /// plugin sees the same pointer for both but must not rely on the input being
    /// the network's own tensor. An input is aliased to at most one output.
    fn aliased_input(&self, _output: usize) -> Option<usize> {
        None
    }

    /// Bytes of scratch device memory one run needs. Asked at build time with the
    /// largest shape each tensor can take (`data` is null then); the default is none.
    /// A panic counts as none.
    fn workspace_bytes(&self, _inputs: &[PluginTensor], _outputs: &[PluginTensor]) -> usize {
        0
    }

    /// [`CustomPlugin::enqueue`] with the scratch memory [`CustomPlugin::workspace_bytes`]
    /// asked for: `workspace` is at least that many bytes on the device (null when it
    /// asked for none), valid until the work on `stream` finishes. The default ignores
    /// it and calls `enqueue`, so a plugin that needs none implements only that.
    fn enqueue_with_workspace(
        &self,
        inputs: &[PluginTensor],
        outputs: &[PluginTensor],
        _workspace: *mut c_void,
        stream: *mut c_void,
    ) -> bool {
        self.enqueue(inputs, outputs, stream)
    }
}

type Factory = dyn Fn(&[u8]) -> Option<Box<dyn CustomPlugin>> + Send + Sync;

/// What a C++ plugin object holds a counted reference to.
struct Instance {
    plugin: Box<dyn CustomPlugin>,
    state: Vec<u8>,
    /// Asked once: the C++ side sizes arrays by it.
    outputs: i32,
}

/// Run `f`, turning a panic into `on_panic`: unwinding must not reach C++.
fn guard<T>(on_panic: T, f: impl FnOnce() -> T) -> T {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or(on_panic)
}

/// # Safety
/// `ptr` is valid for `len` reads, or `len` is not positive.
unsafe fn slice<'a, T>(ptr: *const T, len: i32) -> &'a [T] {
    if ptr.is_null() || len <= 0 {
        &[]
    } else {
        // SAFETY: the caller's contract.
        unsafe { core::slice::from_raw_parts(ptr, len as usize) }
    }
}

// The callbacks below are only reached through the C++ plugin object, which
// passes back the handle it was given: an `Arc<Instance>` or a leaked factory.

unsafe extern "C" fn create(factory: *const c_void, state: *const u8, len: i32) -> *const c_void {
    guard(core::ptr::null(), || {
        // SAFETY: `factory` is the leaked `Box<Factory>` from `register_plugin`.
        let factory = unsafe { &*(factory as *const Box<Factory>) };
        // SAFETY: TensorRT gives `len` bytes at `state`.
        match factory(unsafe { slice(state, len) }) {
            Some(plugin) => {
                let state = plugin.state();
                let outputs = i32::try_from(plugin.output_count());
                let (Ok(outputs @ 1..), Ok(_)) = (outputs, i32::try_from(state.len())) else {
                    return core::ptr::null();
                };
                Arc::into_raw(Arc::new(Instance {
                    plugin,
                    state,
                    outputs,
                }))
                .cast()
            }
            None => core::ptr::null(),
        }
    })
}

unsafe extern "C" fn retain(instance: *const c_void) {
    // SAFETY: `instance` came from `Arc::into_raw` and is still counted.
    unsafe { Arc::increment_strong_count(instance as *const Instance) };
}

unsafe extern "C" fn release(instance: *const c_void) {
    guard((), || {
        // SAFETY: each C++ object releases its one count once.
        unsafe { Arc::decrement_strong_count(instance as *const Instance) };
    });
}

/// # Safety
/// `instance` is a live handle from [`create`].
unsafe fn instance<'a>(instance: *const c_void) -> &'a Instance {
    // SAFETY: the caller's contract.
    unsafe { &*(instance as *const Instance) }
}

unsafe extern "C" fn output_count(handle: *const c_void) -> i32 {
    // SAFETY: a live handle.
    unsafe { instance(handle) }.outputs
}

/// Fill `source` (input index, or -1) and `value` (axis, or the constant) for
/// each dimension of an output; returns the rank, or -1.
unsafe extern "C" fn output_shape(
    handle: *const c_void,
    ranks: *const i32,
    inputs: i32,
    shape_lens: *const i32,
    shape_inputs: i32,
    output: i32,
    source: *mut i32,
    value: *mut i64,
) -> i32 {
    guard(-1, || {
        // SAFETY: TensorRT gives `inputs` ranks.
        let ranks: Vec<usize> = unsafe { slice(ranks, inputs) }
            .iter()
            .map(|&r| r.max(0) as usize)
            .collect();
        // SAFETY: TensorRT gives `shape_inputs` lengths.
        let shape_lens: Vec<usize> = unsafe { slice(shape_lens, shape_inputs) }
            .iter()
            .map(|&n| n.max(0) as usize)
            .collect();
        // SAFETY: a live handle.
        let plugin = &unsafe { instance(handle) }.plugin;
        let Some(dims) =
            plugin.output_shape_with_shapes(output.max(0) as usize, &ranks, &shape_lens)
        else {
            return -1;
        };
        if dims.len() > sys::TRT_MAX_DIMS {
            return -1;
        }
        for (i, dim) in dims.iter().enumerate() {
            let (from, v) = match *dim {
                DimSource::Input { input, axis } => {
                    if ranks.get(input).is_none_or(|&rank| axis >= rank) {
                        return -1;
                    }
                    (input as i32, axis as i64)
                }
                DimSource::ShapeInput { input, index } => {
                    if shape_lens.get(input).is_none_or(|&len| index >= len) {
                        return -1;
                    }
                    (-2 - input as i32, index as i64)
                }
                DimSource::Const(n) if n >= 0 => (-1, n),
                DimSource::Const(_) => return -1,
            };
            // SAFETY: both arrays hold `TRT_MAX_DIMS` entries and `i` is below that.
            unsafe {
                source.add(i).write(from);
                value.add(i).write(v);
            }
        }
        dims.len() as i32
    })
}

unsafe extern "C" fn state(handle: *const c_void, len: *mut i32) -> *const u8 {
    // SAFETY: a live handle; `create` checked that the length fits.
    let state = &unsafe { instance(handle) }.state;
    // SAFETY: `len` is writable.
    unsafe { len.write(state.len() as i32) };
    state.as_ptr()
}

unsafe extern "C" fn enqueue(
    handle: *const c_void,
    inputs: *const ffi::trtPluginTensor_t,
    n_inputs: i32,
    outputs: *const ffi::trtPluginTensor_t,
    n_outputs: i32,
    workspace: *mut c_void,
    stream: *mut c_void,
) -> bool {
    guard(false, || {
        let (Some(inputs), Some(outputs)) =
            (tensors(inputs, n_inputs), tensors(outputs, n_outputs))
        else {
            return false;
        };
        // SAFETY: a live handle.
        unsafe { instance(handle) }
            .plugin
            .enqueue_with_workspace(&inputs, &outputs, workspace, stream)
    })
}

/// An element type from the value TensorRT uses, or `None` for one this crate does not name.
fn data_type(raw: i32) -> Option<DataType> {
    Some(match raw {
        0 => DataType::Float,
        1 => DataType::Half,
        2 => DataType::Int8,
        3 => DataType::Int32,
        4 => DataType::Bool,
        5 => DataType::Uint8,
        6 => DataType::Fp8,
        7 => DataType::BFloat16,
        8 => DataType::Int64,
        9 => DataType::Int4,
        10 => DataType::Fp4,
        _ => return None,
    })
}

/// The shim's tensor array as [`PluginTensor`]s, or `None` if one has a type this crate does not name.
fn tensors(ptr: *const ffi::trtPluginTensor_t, len: i32) -> Option<Vec<PluginTensor>> {
    // SAFETY: the shim passes arrays of the stated lengths.
    unsafe { slice::<ffi::trtPluginTensor_t>(ptr, len) }
        .iter()
        .map(|t| {
            Some(PluginTensor {
                data: t.data,
                dims: Dims::from_raw(t.dims),
                dtype: data_type(t.dtype)?,
            })
        })
        .collect()
}

unsafe extern "C" fn output_type(
    handle: *const c_void,
    output: i32,
    inputs: *const i32,
    n_inputs: i32,
) -> i32 {
    guard(-1, || {
        // SAFETY: TensorRT gives `n_inputs` types.
        let Some(types) = unsafe { slice(inputs, n_inputs) }
            .iter()
            .map(|&t| data_type(t))
            .collect::<Option<Vec<_>>>()
        else {
            return -1;
        };
        // SAFETY: a live handle.
        unsafe { instance(handle) }
            .plugin
            .output_type(output.max(0) as usize, &types)
            .map_or(-1, |t| t as i32)
    })
}

unsafe extern "C" fn aliased_input(handle: *const c_void, output: i32) -> i32 {
    guard(-1, || {
        // SAFETY: a live handle.
        unsafe { instance(handle) }
            .plugin
            .aliased_input(output.max(0) as usize)
            .and_then(|input| i32::try_from(input).ok())
            .unwrap_or(-1)
    })
}

unsafe extern "C" fn supports_types(handle: *const c_void, types: *const i32, n: i32) -> bool {
    guard(false, || {
        // SAFETY: TensorRT gives `n` types.
        let Some(types) = unsafe { slice(types, n) }
            .iter()
            .map(|&t| data_type(t))
            .collect::<Option<Vec<_>>>()
        else {
            return false;
        };
        // SAFETY: a live handle.
        unsafe { instance(handle) }.plugin.supports_types(&types)
    })
}

unsafe extern "C" fn workspace_size(
    handle: *const c_void,
    inputs: *const ffi::trtPluginTensor_t,
    n_inputs: i32,
    outputs: *const ffi::trtPluginTensor_t,
    n_outputs: i32,
) -> i64 {
    guard(-1, || {
        let (Some(inputs), Some(outputs)) =
            (tensors(inputs, n_inputs), tensors(outputs, n_outputs))
        else {
            return 0;
        };
        // SAFETY: a live handle.
        unsafe { instance(handle) }
            .plugin
            .workspace_bytes(&inputs, &outputs)
            .try_into()
            .unwrap_or(i64::MAX)
    })
}

static VTABLE: ffi::trtRustPluginVTable = ffi::trtRustPluginVTable {
    create,
    retain,
    release,
    output_count,
    output_shape,
    state,
    enqueue,
    workspace_size,
    output_type,
    supports_types,
    aliased_input,
};

/// Register a Rust plugin under `name` and `version` in the default namespace,
/// for the rest of the process. `factory` builds it from the state bytes; `None`
/// rejects them. Fails if TensorRT already has that name and version.
pub fn register_plugin(
    name: &str,
    version: &str,
    factory: impl Fn(&[u8]) -> Option<Box<dyn CustomPlugin>> + Send + Sync + 'static,
) -> Result<()> {
    let registry = PluginRegistry::global()?;
    let name = CString::new(name)?;
    let version = CString::new(version)?;
    let factory: Box<Box<Factory>> = Box::new(Box::new(factory));
    let factory = Box::into_raw(factory);
    // SAFETY: the registry is live, both strings outlive the call (the shim copies
    // them), `VTABLE` is static, and `factory` stays valid while registered.
    let ok = unsafe {
        ffi::trtRegisterRustPlugin(
            registry.as_raw(),
            name.as_ptr(),
            version.as_ptr(),
            factory.cast(),
            &VTABLE,
        )
    };
    if ok {
        Ok(())
    } else {
        // SAFETY: TensorRT did not take the creator, so nothing else holds it.
        drop(unsafe { Box::from_raw(factory) });
        Err(Error::Call {
            op: "IPluginRegistry::registerCreator",
        })
    }
}
